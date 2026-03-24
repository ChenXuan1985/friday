"""
Test suite for API testing routes in Friday AI Test Agent.

This module contains comprehensive tests for the /testapi endpoint, covering:
- RESTful API endpoint testing
- Request/response validation
- Error status code handling
- File upload validation
- Form data processing
- Data serialization/deserialization
- Edge cases and boundary conditions

NOTE: This test suite uses aggressive import interception and mocking to avoid
loading heavy dependencies like PyTorch, transformers, and langchain which
may not be available in all test environments or require significant memory.
"""

import sys
import os

# Enable aggressive import interception
import builtins

class ImportInterceptor:
    def __init__(self):
        self.original_import = builtins.__import__
        self.mocked_modules = {}
        
    def create_mock(self, name):
        """Create a mock class/module that can handle any attribute access."""
        class Mock:
            def __getattr__(self, attr):
                if attr.startswith('__') and attr.endswith('__'):
                    raise AttributeError(attr)
                return Mock()
            def __call__(self, *args, **kwargs):
                return Mock()
            @classmethod
            def __getitem__(cls, key):
                return Mock()
                
        mock = Mock()
        mock.__name__ = name
        mock.__file__ = f'/mock/{name}.py'
        mock.__path__ = [f'/mock/{name}']
        mock.__loader__ = None
        mock.__spec__ = None
        return mock
    
    def mock_import(self, name, *args, **kwargs):
        # Intercept and mock heavy modules
        heavy_modules = [
            'torch', 'transformers', 'langchain', 'langchain_community',
            'langchain_core', 'langchain_google_genai', 'langchain_openai',
            'langchain_mistralai', 'langchain_ollama', 'chromadb',
            'sentence_transformers', 'browser_use', 'playwright', 'scrapy',
            'github', 'atlassian', 'google', 'google.cloud',
        ]
        
        for prefix in heavy_modules:
            if name.startswith(prefix):
                if name not in self.mocked_modules:
                    self.mocked_modules[name] = self.create_mock(name)
                    sys.modules[name] = self.mocked_modules[name]
                return self.mocked_modules[name]
        
        return self.original_import(name, *args, **kwargs)

# Install the interceptor
interceptor = ImportInterceptor()
builtins.__import__ = interceptor.mock_import

import json
import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from friday.api.app import app
from friday.api.schemas.api_test import ApiTestRequest, ApiTestResponse


class TestAPIRoutes:
    """Comprehensive test suite for API testing routes."""

    @pytest.fixture
    def client(self):
        """Create test client for API testing."""
        return TestClient(app)

    @pytest.fixture
    def valid_openapi_spec_yaml(self):
        """Return a valid OpenAPI specification in YAML format."""
        return """
openapi: 3.0.0
info:
  title: Test API
  version: 1.0.0
  description: A test API for testing purposes
servers:
  - url: https://api.example.com/v1
paths:
  /users:
    get:
      summary: List all users
      responses:
        '200':
          description: Successful response
          content:
            application/json:
              schema:
                type: array
                items:
                  $ref: '#/components/schemas/User'
    post:
      summary: Create a user
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/User'
      responses:
        '201':
          description: User created
  /users/{userId}:
    get:
      summary: Get a user by ID
      parameters:
        - name: userId
          in: path
          required: true
          schema:
            type: integer
      responses:
        '200':
          description: Successful response
        '404':
          description: User not found
components:
  schemas:
    User:
      type: object
      properties:
        id:
          type: integer
        name:
          type: string
        email:
          type: string
"""

    @pytest.fixture
    def invalid_openapi_spec(self):
        """Return an invalid OpenAPI specification."""
        return """
invalid: yaml
not: a valid openapi spec
"""

    @pytest.mark.asyncio
    async def test_api_test_endpoint_success(self, client, valid_openapi_spec_yaml):
        """Test successful API test endpoint with valid OpenAPI spec."""
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api.return_value = {
                'success': True,
                'message': 'API testing completed successfully',
                'total_tests': 10,
                'paths_tested': ['/users', '/users/{userId}'],
                'passed_tests': 8,
                'failed_tests': 2,
                'error_tests': 0,
                'success_rate': 0.8
            }
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com",
                    "output": "test_results.md",
                    "provider": "openai"
                },
                files={"spec_upload": ("spec.yaml", valid_openapi_spec_yaml, "application/yaml")}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert "message" in data
            assert "total_tests" in data
            assert "paths_tested" in data
            assert "passed_tests" in data
            assert "failed_tests" in data
            assert "error_tests" in data
            assert "success_rate" in data

    @pytest.mark.asyncio
    async def test_api_test_endpoint_missing_file(self, client):
        """Test API test endpoint with missing file upload."""
        response = client.post(
            "/api/v1/testapi",
            data={
                "base_url": "https://api.example.com",
                "output": "test_results.md",
                "provider": "openai"
            }
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_api_test_endpoint_invalid_spec(self, client, invalid_openapi_spec):
        """Test API test endpoint with invalid OpenAPI spec."""
        response = client.post(
            "/api/v1/testapi",
            data={
                "base_url": "https://api.example.com",
                "output": "test_results.md",
                "provider": "openai"
            },
            files={"spec_upload": ("spec.yaml", invalid_openapi_spec, "application/yaml")}
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_api_test_endpoint_missing_base_url(self, client, valid_openapi_spec_yaml):
        """Test API test endpoint with missing base_url parameter."""
        response = client.post(
            "/api/v1/testapi",
            data={
                "output": "test_results.md",
                "provider": "openai"
            },
            files={"spec_upload": ("spec.yaml", valid_openapi_spec_yaml, "application/yaml")}
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_api_test_endpoint_different_providers(self, client, valid_openapi_spec_yaml):
        """Test API test endpoint with different LLM providers."""
        providers = ["openai", "gemini", "mistral", "ollama"]
        
        for provider in providers:
            with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
                mock_agent = MockAPITestAgent.return_value
                mock_agent.test_api.return_value = {
                    'success': True,
                    'message': f'API testing completed with {provider}',
                    'total_tests': 5,
                    'paths_tested': ['/users'],
                    'passed_tests': 5,
                    'failed_tests': 0,
                    'error_tests': 0,
                    'success_rate': 1.0
                }
                
                response = client.post(
                    "/api/v1/testapi",
                    data={
                        "base_url": "https://api.example.com",
                        "output": "test_results.md",
                        "provider": provider
                    },
                    files={"spec_upload": ("spec.yaml", valid_openapi_spec_yaml, "application/yaml")}
                )
                
                assert response.status_code == 200
                data = response.json()
                assert data["success"] is True
                assert provider in data["message"]

    @pytest.mark.asyncio
    async def test_api_test_endpoint_large_file(self, client):
        """Test API test endpoint with large OpenAPI spec file."""
        # Create a large but valid OpenAPI spec
        large_spec = """
openapi: 3.0.0
info:
  title: Large Test API
  version: 1.0.0
  description: A large API specification for testing
"""
        
        # Add many paths to make it large
        for i in range(100):
            large_spec += f"""
  /resource{i}:
    get:
      summary: Get resource {i}
      responses:
        '200':
          description: Success
"""
        
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api.return_value = {
                'success': True,
                'message': 'Large file processed successfully',
                'total_tests': 100,
                'paths_tested': [f'/resource{i}' for i in range(100)],
                'passed_tests': 100,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            }
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com",
                    "output": "test_results.md",
                    "provider": "openai"
                },
                files={"spec_upload": ("large_spec.yaml", large_spec, "application/yaml")}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert data["total_tests"] == 100

    @pytest.mark.asyncio
    async def test_api_test_endpoint_json_output(self, client, valid_openapi_spec_yaml):
        """Test API test endpoint with JSON output format."""
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api.return_value = {
                'success': True,
                'message': 'API testing completed successfully',
                'total_tests': 5,
                'paths_tested': ['/users'],
                'passed_tests': 5,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            }
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com",
                    "output": "test_results.json",
                    "provider": "openai"
                },
                files={"spec_upload": ("spec.yaml", valid_openapi_spec_yaml, "application/yaml")}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert "test_results.json" in data["message"]

    def test_api_test_health_endpoint(self, client):
        """Test API health endpoint."""
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_api_test_endpoint_edge_case_empty_spec(self, client):
        """Test API test endpoint with empty OpenAPI spec."""
        empty_spec = ""
        
        response = client.post(
            "/api/v1/testapi",
            data={
                "base_url": "https://api.example.com",
                "output": "test_results.md",
                "provider": "openai"
            },
            files={"spec_upload": ("empty_spec.yaml", empty_spec, "application/yaml")}
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_api_test_endpoint_special_characters(self, client):
        """Test API test endpoint with special characters in parameters."""
        valid_spec = """
openapi: 3.0.0
info:
  title: Test API
  version: 1.0.0
paths:
  /test:
    get:
      summary: Test endpoint
      responses:
        '200':
          description: Success
"""
        
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api.return_value = {
                'success': True,
                'message': 'API testing completed successfully',
                'total_tests': 1,
                'paths_tested': ['/test'],
                'passed_tests': 1,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            }
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com/test%20with%20spaces",
                    "output": "test results with spaces.md",
                    "provider": "openai"
                },
                files={"spec_upload": ("spec with spaces.yaml", valid_spec, "application/yaml")}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True