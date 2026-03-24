"""Tests for API test routes.

This module contains comprehensive tests for the API testing endpoints,
covering normal flows, error handling, boundary conditions, and async operations.
"""

import io
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from friday.api.app import app
from friday.api.schemas.api_test import ApiTestRequest, ApiTestResponse


class TestAPIRoutes:
    """Test class for API routes."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    @pytest.fixture
    def valid_openapi_spec(self):
        """Provide a valid OpenAPI spec for testing."""
        return """
openapi: 3.0.0
info:
  title: Test API
  version: 1.0.0
paths:
  /users:
    get:
      summary: Get users
      responses:
        '200':
          description: Success
    post:
      summary: Create user
      responses:
        '201':
          description: Created
  /users/{id}:
    get:
      summary: Get user by ID
      parameters:
        - name: id
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Success
    put:
      summary: Update user
      responses:
        '200':
          description: Success
    delete:
      summary: Delete user
      responses:
        '204':
          description: No Content
"""

    @pytest.fixture
    def invalid_openapi_spec(self):
        """Provide an invalid OpenAPI spec for testing."""
        return """
invalid: yaml
not: a valid openapi spec
"""

    @pytest.mark.asyncio
    def test_api_test_endpoint_with_file_upload(self, client, mock_generator, valid_openapi_spec):
        """Test API test endpoint with file upload - success scenario."""
        response = client.post(
            "/api/v1/testapi",
            data={
                "base_url": "https://api.example.com",
                "output": "test_results.md",
                "provider": "openai"
            },
            files={"spec_upload": ("spec.yaml", valid_openapi_spec, "application/yaml")}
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
        assert isinstance(data["success_rate"], float)

    @pytest.mark.asyncio
    def test_api_test_endpoint_missing_file(self, client):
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
    def test_api_test_endpoint_invalid_spec(self, client, invalid_openapi_spec):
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
    def test_api_test_endpoint_missing_base_url(self, client, valid_openapi_spec):
        """Test API test endpoint with missing base_url parameter."""
        response = client.post(
            "/api/v1/testapi",
            data={
                "output": "test_results.md",
                "provider": "openai"
            },
            files={"spec_upload": ("spec.yaml", valid_openapi_spec, "application/yaml")}
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    def test_api_test_endpoint_different_providers(self, client, valid_openapi_spec):
        """Test API test endpoint with different LLM providers."""
        providers = ["openai", "gemini", "mistral", "ollama"]
        
        for provider in providers:
            with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
                mock_agent = MockAPITestAgent.return_value
                mock_agent.test_api = AsyncMock(return_value={
                    'success': True,
                    'message': f'API testing completed with {provider}',
                    'total_tests': 5,
                    'paths_tested': ['/users'],
                    'passed_tests': 5,
                    'failed_tests': 0,
                    'error_tests': 0,
                    'success_rate': 1.0
                })
                
                response = client.post(
                    "/api/v1/testapi",
                    data={
                        "base_url": "https://api.example.com",
                        "output": "test_results.md",
                        "provider": provider
                    },
                    files={"spec_upload": ("spec.yaml", valid_openapi_spec, "application/yaml")}
                )
                
                assert response.status_code == 200
                data = response.json()
                assert data["success"] is True
                assert provider in data["message"]

    @pytest.mark.asyncio
    def test_api_test_endpoint_large_file(self, client):
        """Test API test endpoint with large OpenAPI spec file."""
        # Create a large but valid OpenAPI spec
        large_spec = """
openapi: 3.0.0
info:
  title: Large Test API
  version: 1.0.0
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
            mock_agent.test_api = AsyncMock(return_value={
                'success': True,
                'message': 'Large file processed successfully',
                'total_tests': 100,
                'paths_tested': [f'/resource{i}' for i in range(100)],
                'passed_tests': 100,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            })
            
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
    def test_api_test_endpoint_json_output(self, client, valid_openapi_spec):
        """Test API test endpoint with JSON output format."""
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api = AsyncMock(return_value={
                'success': True,
                'message': 'API testing completed successfully',
                'total_tests': 5,
                'paths_tested': ['/users'],
                'passed_tests': 5,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            })
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com",
                    "output": "test_results.json",
                    "provider": "openai"
                },
                files={"spec_upload": ("spec.yaml", valid_openapi_spec, "application/yaml")}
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
    def test_api_test_endpoint_edge_case_empty_spec(self, client):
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
    def test_api_test_endpoint_special_characters(self, client, valid_openapi_spec):
        """Test API test endpoint with special characters in parameters."""
        with patch('friday.api.routes.api_test.APITestAgent') as MockAPITestAgent:
            mock_agent = MockAPITestAgent.return_value
            mock_agent.test_api = AsyncMock(return_value={
                'success': True,
                'message': 'API testing completed successfully',
                'total_tests': 1,
                'paths_tested': ['/test'],
                'passed_tests': 1,
                'failed_tests': 0,
                'error_tests': 0,
                'success_rate': 1.0
            })
            
            response = client.post(
                "/api/v1/testapi",
                data={
                    "base_url": "https://api.example.com/test%20with%20spaces",
                    "output": "test results with spaces.md",
                    "provider": "openai"
                },
                files={"spec_upload": ("spec with spaces.yaml", valid_openapi_spec, "application/yaml")}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True