"""
Test suite for TestCaseGenerator module.

This module contains comprehensive tests for the TestCaseGenerator class,
including tests for LangChain integration, prompt template formatting,
vector search functionality, and test case generation.
"""

from typing import List, Dict
from unittest.mock import Mock, patch, MagicMock

import pytest
from langchain_core.prompts import PromptTemplate

from friday.services.test_generator import TestCaseGenerator


class TestTestCaseGenerator:
    """Test suite for the TestCaseGenerator class."""

    @pytest.fixture
    def mock_llm(self) -> MagicMock:
        """Create a mock LLM client that mimics LangChain's invoke behavior."""
        mock = MagicMock()
        mock.invoke = MagicMock()
        return mock

    @pytest.fixture
    def mock_embeddings_service(self) -> MagicMock:
        """Create a mock EmbeddingsService for testing."""
        mock = MagicMock()
        mock.create_database = MagicMock()
        mock.similarity_search = MagicMock()
        return mock

    @pytest.fixture
    def test_generator(
        self,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> TestCaseGenerator:
        """Create a TestCaseGenerator instance with mocked dependencies."""
        with patch('friday.services.test_generator.get_llm_client', return_value=mock_llm):
            with patch('friday.services.test_generator.EmbeddingsService', return_value=mock_embeddings_service):
                generator = TestCaseGenerator(provider='openai')
                # Ensure our mocks are properly set
                generator.llm = mock_llm
                generator.embeddings_service = mock_embeddings_service
                return generator

    def test_initialization_success(self) -> None:
        """Test successful initialization of TestCaseGenerator."""
        mock_llm = MagicMock()
        mock_embeddings_service = MagicMock()

        with patch('friday.services.test_generator.get_llm_client', return_value=mock_llm):
            with patch('friday.services.test_generator.EmbeddingsService', return_value=mock_embeddings_service):
                generator = TestCaseGenerator(provider='gemini')

                assert generator.llm == mock_llm
                assert generator.embeddings_service == mock_embeddings_service
                assert isinstance(generator.prompt, PromptTemplate)
                assert generator.chain is not None

    def test_initialization_with_all_providers(self) -> None:
        """Test initialization with all supported LLM providers."""
        providers = ['gemini', 'openai', 'ollama', 'mistral']
        mock_llm = MagicMock()
        mock_embeddings_service = MagicMock()

        for provider in providers:
            with patch('friday.services.test_generator.get_llm_client', return_value=mock_llm):
                with patch('friday.services.test_generator.EmbeddingsService', return_value=mock_embeddings_service):
                    generator = TestCaseGenerator(provider=provider)
                    assert generator.llm is not None

    def test_prompt_template_structure(self) -> None:
        """Test that the prompt template has the correct structure and variables."""
        mock_llm = MagicMock()
        mock_embeddings_service = MagicMock()

        with patch('friday.services.test_generator.get_llm_client', return_value=mock_llm):
            with patch('friday.services.test_generator.EmbeddingsService', return_value=mock_embeddings_service):
                generator = TestCaseGenerator()

                # Verify prompt template variables
                assert set(generator.prompt.input_variables) == {'requirement', 'context'}

                # Verify template content contains required sections
                template = generator.template
                assert 'Requirement:' in template
                assert 'Related Context:' in template
                assert 'Test Case ID:' in template
                assert 'Title:' in template
                assert 'Preconditions:' in template
                assert 'Test Steps:' in template
                assert 'Expected Results:' in template

    def test_prompt_template_formatting(self) -> None:
        """Test that the prompt template correctly formats with input variables."""
        mock_llm = MagicMock()
        mock_embeddings_service = MagicMock()

        with patch('friday.services.test_generator.get_llm_client', return_value=mock_llm):
            with patch('friday.services.test_generator.EmbeddingsService', return_value=mock_embeddings_service):
                generator = TestCaseGenerator()

                # Test formatting with sample values
                requirement = 'User should be able to login'
                context = 'Login page has username and password fields'

                formatted_prompt = generator.prompt.format(
                    requirement=requirement,
                    context=context
                )

                # Verify the variables are in the formatted prompt
                assert requirement in formatted_prompt
                assert context in formatted_prompt

    def test_initialize_context_success(
        self,
        test_generator: TestCaseGenerator,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test successful initialization of context database."""
        # Arrange
        documents = [
            'This is a test document about user authentication.',
            'User login requires valid credentials.',
            'Password must be at least 8 characters long.'
        ]

        # Act
        test_generator.initialize_context(documents)

        # Assert
        mock_embeddings_service.create_database.assert_called_once_with(documents)

    def test_initialize_context_empty_list(
        self,
        test_generator: TestCaseGenerator,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test initialize_context with empty document list."""
        # Arrange
        documents: List[str] = []

        # Act
        test_generator.initialize_context(documents)

        # Assert
        mock_embeddings_service.create_database.assert_called_once_with(documents)

    def test_initialize_context_single_document(
        self,
        test_generator: TestCaseGenerator,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test initialize_context with a single document."""
        # Arrange
        documents = ['Only one test document containing context information.']

        # Act
        test_generator.initialize_context(documents)

        # Assert
        mock_embeddings_service.create_database.assert_called_once_with(documents)

    def test_generate_test_cases_success(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test successful test case generation with context retrieval."""
        # Arrange
        requirement = 'User should be able to login with valid credentials.'
        expected_contexts = [
            'User authentication requires valid username and password.',
            'Login page has username and password fields.',
            'Valid credentials are checked against database.'
        ]
        llm_response = """
         - Test Case ID: TC-001
         - Title: Successful login with valid credentials
         - Preconditions: User has an active account
         - Test Steps:
             1. Navigate to login page
             2. Enter valid username
             3. Enter valid password
             4. Click login button
         - Expected Results: User is redirected to dashboard
        """

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.return_value = llm_response

        # Act
        result = test_generator.generate_test_cases(requirement)

        # Assert
        assert result == llm_response
        # Verify similarity search was called with the requirement
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
        # Verify LLM was invoked
        mock_llm.invoke.assert_called_once()

        # Verify the chain was called with correct inputs
        call_args = mock_llm.invoke.call_args
        assert call_args is not None
        invoke_input = call_args[0][0]
        assert invoke_input['requirement'] == requirement
        assert 'context' in invoke_input
        # Verify contexts are properly joined
        assert invoke_input['context'] == '\n\n'.join(expected_contexts)

    def test_generate_test_cases_without_context(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test test case generation when no relevant context is found."""
        # Arrange
        requirement = 'User should see error message on invalid login.'
        expected_contexts: List[str] = []  # No context found
        llm_response = """
         - Test Case ID: TC-002
         - Title: Error message on invalid credentials
         - Preconditions: User is on login page
         - Test Steps:
             1. Enter invalid credentials
             2. Click login
         - Expected Results: Error message is displayed
        """

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.return_value = llm_response

        # Act
        result = test_generator.generate_test_cases(requirement)

        # Assert
        assert result == llm_response
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
        mock_llm.invoke.assert_called_once()

        # Verify empty context is handled
        call_args = mock_llm.invoke.call_args
        assert call_args is not None
        invoke_input = call_args[0][0]
        assert invoke_input['context'] == ''  # Empty string when joining empty list

    def test_generate_test_cases_llm_exception(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test that LLM exceptions are propagated correctly."""
        # Arrange
        requirement = 'User should be able to logout.'
        expected_contexts = ['Logout button is in the header.']

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.side_effect = Exception('LLM API Rate Limit Exceeded')

        # Act & Assert
        with pytest.raises(Exception, match='LLM API Rate Limit Exceeded'):
            test_generator.generate_test_cases(requirement)

        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
        mock_llm.invoke.assert_called_once()

    def test_generate_test_cases_embeddings_exception(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test that embeddings service exceptions are propagated correctly."""
        # Arrange
        requirement = 'User should see dashboard after login.'

        mock_embeddings_service.similarity_search.side_effect = Exception('Vector DB Connection Failed')

        # Act & Assert
        with pytest.raises(Exception, match='Vector DB Connection Failed'):
            test_generator.generate_test_cases(requirement)

        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
        mock_llm.invoke.assert_not_called()

    def test_generate_test_cases_empty_requirement(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test test case generation with empty requirement string."""
        # Arrange
        requirement = ''
        expected_contexts = ['Some context here.']
        llm_response = 'No valid requirement provided to generate test cases.'

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.return_value = llm_response

        # Act
        result = test_generator.generate_test_cases(requirement)

        # Assert
        assert result == llm_response
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
        mock_llm.invoke.assert_called_once()

    def test_generate_test_cases_special_characters(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test test case generation with special characters in requirement."""
        # Arrange
        requirement = 'User should enter valid email: test@example.com & password!'
        expected_contexts = ['Email validation follows standard format.']
        llm_response = """
         - Test Case ID: TC-003
         - Title: Special characters in input
         - Preconditions: None
         - Test Steps:
             1. Enter special characters
         - Expected Results: System handles correctly
        """

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.return_value = llm_response

        # Act
        result = test_generator.generate_test_cases(requirement)

        # Assert
        assert result == llm_response
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)

    def test_generate_test_cases_long_requirement(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test test case generation with very long requirement text."""
        # Arrange
        requirement = (
            'The system shall implement a comprehensive user authentication '
            'and authorization mechanism that supports multiple authentication '
            'providers, including OAuth2, SAML, and local database authentication. '
            'Additionally, the system must enforce password complexity requirements, '
            'including minimum length of 12 characters, at least one uppercase letter, '
            'one lowercase letter, one number, and one special character.'
        )
        expected_contexts = [
            'Password complexity requirements include length and character types.',
            'Multi-provider authentication support.',
            'Authorization checks for secured endpoints.'
        ]
        llm_response = """
         - Test Case ID: TC-004
         - Title: Complex authentication requirements
         - Preconditions: Security policies are configured
         - Test Steps:
             1. Test password complexity
             2. Test multi-provider auth
         - Expected Results: All security requirements are enforced
        """

        mock_embeddings_service.similarity_search.return_value = expected_contexts
        mock_llm.invoke.return_value = llm_response

        # Act
        result = test_generator.generate_test_cases(requirement)

        # Assert
        assert result == llm_response
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)

    def test_chain_integration_flow(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test the complete integration flow between components."""
        # Arrange
        requirement = 'Test the complete integration flow.'
        expected_contexts = ['Context document 1', 'Context document 2']
        expected_joined_context = '\n\n'.join(expected_contexts)

        mock_embeddings_service.similarity_search.return_value = expected_contexts

        # Capture what was passed to invoke
        captured_input = None

        def capture_invoke(inputs: Dict) -> str:
            nonlocal captured_input
            captured_input = inputs
            return 'Generated test cases response'

        mock_llm.invoke = capture_invoke

        # Act
        test_generator.generate_test_cases(requirement)

        # Assert - verify the complete data flow
        assert captured_input is not None
        assert captured_input['requirement'] == requirement
        assert captured_input['context'] == expected_joined_context

    def test_context_document_formatting(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test that multiple context documents are properly joined with separators."""
        # Arrange
        requirement = 'User registration flow testing.'
        contexts = [
            'First context document about registration.',
            'Second context about validation rules.',
            'Third context about email verification.'
        ]
        expected_joined_context = '\n\n'.join(contexts)

        mock_embeddings_service.similarity_search.return_value = contexts
        mock_llm.invoke.return_value = 'Test cases generated'

        # Act
        test_generator.generate_test_cases(requirement)

        # Assert
        call_args = mock_llm.invoke.call_args
        assert call_args is not None
        invoke_input = call_args[0][0]
        assert invoke_input['context'] == expected_joined_context

    def test_search_query_construction(
        self,
        test_generator: TestCaseGenerator,
        mock_llm: MagicMock,
        mock_embeddings_service: MagicMock
    ) -> None:
        """Test that the search query is correctly constructed from the requirement."""
        # Arrange
        requirement = 'Password reset functionality'

        mock_embeddings_service.similarity_search.return_value = []
        mock_llm.invoke.return_value = 'Test cases'

        # Act
        test_generator.generate_test_cases(requirement)

        # Assert - verify the search query matches the requirement
        # (search_query = f"{requirement}" in source)
        mock_embeddings_service.similarity_search.assert_called_once_with(requirement)
