"""Tests for test case generator functionality."""

from typing import List
from unittest.mock import MagicMock, patch
import pytest

from friday.services.test_generator import TestCaseGenerator


class TestTestCaseGenerator:
    """Test TestCaseGenerator class functionality."""

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_init_default_provider(self, mock_embeddings, mock_llm):
        """Test TestCaseGenerator initialization with default provider."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator()
        
        mock_llm.assert_called_once_with("openai")
        mock_embeddings.assert_called_once_with(provider="openai")
        assert generator.llm is not None
        assert generator.embeddings_service is not None

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_init_custom_provider(self, mock_embeddings, mock_llm):
        """Test TestCaseGenerator initialization with custom provider."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator(provider="gemini")
        
        mock_llm.assert_called_once_with("gemini")
        mock_embeddings.assert_called_once_with(provider="gemini")

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_template_structure(self, mock_embeddings, mock_llm):
        """Test that the prompt template is properly structured."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator()
        
        # Check that template contains expected placeholders
        assert "{requirement}" in generator.template
        assert "{context}" in generator.template
        assert "Test Case ID" in generator.template
        assert "Title" in generator.template
        assert "Test Steps" in generator.template
        assert "Expected Results" in generator.template

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_template_format(self, mock_embeddings, mock_llm):
        """Test that template can be formatted with required parameters."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator()
        
        # Test template formatting
        formatted = generator.template.format(
            requirement="Test user login functionality",
            context="User authentication system with OAuth2"
        )
        
        assert "Test user login functionality" in formatted
        assert "User authentication system with OAuth2" in formatted
        assert "{requirement}" not in formatted
        assert "{context}" not in formatted

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    @patch("friday.services.test_generator.PromptTemplate")
    def test_prompt_template_integration(self, mock_prompt_template, mock_embeddings, mock_llm):
        """Test integration with LangChain PromptTemplate."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        mock_template = MagicMock()
        mock_prompt_template.return_value = mock_template
        
        generator = TestCaseGenerator()
        
        # Verify PromptTemplate is imported (should not raise ImportError)
        from langchain_core.prompts import PromptTemplate
        assert PromptTemplate is not None

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_embeddings_service_integration(self, mock_embeddings_class, mock_llm):
        """Test integration with EmbeddingsService."""
        mock_llm.return_value = MagicMock()
        mock_embeddings_instance = MagicMock()
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        generator = TestCaseGenerator(provider="gemini")
        
        # Verify EmbeddingsService was initialized with correct provider
        mock_embeddings_class.assert_called_once_with(provider="gemini")
        assert generator.embeddings_service == mock_embeddings_instance

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_llm_client_integration(self, mock_embeddings, mock_llm_client):
        """Test integration with LLM client."""
        mock_llm_instance = MagicMock()
        mock_llm_client.return_value = mock_llm_instance
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator(provider="mistral")
        
        # Verify LLM client was created with correct provider
        mock_llm_client.assert_called_once_with("mistral")
        assert generator.llm == mock_llm_instance


class TestTestCaseGeneratorCoreFunctionality:
    """Test core functionality of TestCaseGenerator."""

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_initialize_context(self, mock_embeddings_class, mock_llm):
        """Test initialize_context method with documents."""
        mock_llm.return_value = MagicMock()
        mock_embeddings_instance = MagicMock()
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        generator = TestCaseGenerator()
        
        # Test documents
        documents: List[str] = [
            "Document 1: User authentication flow",
            "Document 2: API endpoints documentation",
            "Document 3: Database schema"
        ]
        
        generator.initialize_context(documents)
        
        # Verify create_database was called with documents
        mock_embeddings_instance.create_database.assert_called_once_with(documents)

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_initialize_context_empty_list(self, mock_embeddings_class, mock_llm):
        """Test initialize_context with empty document list."""
        mock_llm.return_value = MagicMock()
        mock_embeddings_instance = MagicMock()
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        generator = TestCaseGenerator()
        
        generator.initialize_context([])
        
        # Verify create_database was called with empty list
        mock_embeddings_instance.create_database.assert_called_once_with([])

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_success(self, mock_embeddings_class, mock_llm):
        """Test successful test case generation."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.return_value = [
            "Context 1: Authentication requirements",
            "Context 2: User flow documentation"
        ]
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        # Mock the chain invoke
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = """
        - Test Case ID: TC-001
        - Title: Verify user login with valid credentials
        - Preconditions: User account exists
        - Test Steps:
            1. Navigate to login page
            2. Enter valid username and password
            3. Click login button
        - Expected Results: User is successfully logged in
        """
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = mock_chain
            generator.template = "{requirement} {context}"
        
        result = generator.generate_test_cases("Test user login functionality")
        
        # Verify similarity search was called
        mock_embeddings_instance.similarity_search.assert_called_once_with("Test user login functionality")
        
        # Verify chain was invoked with correct parameters
        mock_chain.invoke.assert_called_once()
        call_args = mock_chain.invoke.call_args[0][0]
        assert "requirement" in call_args
        assert "context" in call_args
        assert "Test user login functionality" in call_args["requirement"]
        
        # Verify result
        assert "TC-001" in result
        assert "Verify user login with valid credentials" in result

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_no_context(self, mock_embeddings_class, mock_llm):
        """Test test case generation with no relevant context."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.return_value = []
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Generated test cases with no context"
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = mock_chain
            generator.template = "{requirement} {context}"
        
        result = generator.generate_test_cases("Test new feature")
        
        # Verify empty context is handled
        mock_chain.invoke.assert_called_once()
        call_args = mock_chain.invoke.call_args[0][0]
        assert call_args["context"] == ""
        assert result == "Generated test cases with no context"

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_multiple_contexts(self, mock_embeddings_class, mock_llm):
        """Test test case generation with multiple context documents."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.return_value = [
            "Context 1",
            "Context 2",
            "Context 3"
        ]
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Test cases with multiple contexts"
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = mock_chain
            generator.template = "{requirement} {context}"
        
        generator.generate_test_cases("Complex requirement")
        
        # Verify contexts are joined with double newline
        call_args = mock_chain.invoke.call_args[0][0]
        assert "Context 1\n\nContext 2\n\nContext 3" in call_args["context"]

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_llm_error(self, mock_embeddings_class, mock_llm):
        """Test error handling when LLM invocation fails."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.return_value = ["Some context"]
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = Exception("LLM service unavailable")
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = mock_chain
            generator.template = "{requirement} {context}"
        
        with pytest.raises(Exception, match="LLM service unavailable"):
            generator.generate_test_cases("Test requirement")

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_embedding_search_error(self, mock_embeddings_class, mock_llm):
        """Test error handling when embedding search fails."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.side_effect = Exception("Vector DB connection failed")
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = MagicMock()
            generator.template = "{requirement} {context}"
        
        with pytest.raises(Exception, match="Vector DB connection failed"):
            generator.generate_test_cases("Test requirement")


class TestTestCaseGeneratorEdgeCases:
    """Test edge cases and error conditions."""

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_empty_requirement_template(self, mock_embeddings, mock_llm):
        """Test template with empty requirement."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator()
        
        formatted = generator.template.format(
            requirement="",
            context="Some context"
        )
        
        # Should not crash and should handle empty requirement
        assert "Requirement:" in formatted
        assert "Some context" in formatted

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_none_values_template(self, mock_embeddings, mock_llm):
        """Test template with None values."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        generator = TestCaseGenerator()
        
        # Should handle None values gracefully
        formatted = generator.template.format(
            requirement=str(None),
            context=str(None)
        )
        
        assert "None" in formatted

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_all_providers_supported(self, mock_embeddings, mock_llm):
        """Test that all supported providers can be initialized."""
        mock_llm.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        providers = ["openai", "gemini", "mistral", "ollama"]
        
        for provider in providers:
            mock_llm.reset_mock()
            mock_embeddings.reset_mock()
            
            generator = TestCaseGenerator(provider=provider)
            
            mock_llm.assert_called_once_with(provider)
            mock_embeddings.assert_called_once_with(provider=provider)
            assert generator is not None

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_initialize_context_with_large_documents(self, mock_embeddings_class, mock_llm):
        """Test initialize_context with large document list."""
        mock_llm.return_value = MagicMock()
        mock_embeddings_instance = MagicMock()
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        generator = TestCaseGenerator()
        
        # Create large document list
        large_documents: List[str] = [f"Document content {i}" for i in range(100)]
        
        generator.initialize_context(large_documents)
        
        # Verify create_database was called with all documents
        mock_embeddings_instance.create_database.assert_called_once_with(large_documents)

    @patch("friday.services.test_generator.get_llm_client")
    @patch("friday.services.test_generator.EmbeddingsService")
    def test_generate_test_cases_special_characters(self, mock_embeddings_class, mock_llm):
        """Test test case generation with special characters in requirement."""
        mock_llm_instance = MagicMock()
        mock_llm.return_value = mock_llm_instance
        
        mock_embeddings_instance = MagicMock()
        mock_embeddings_instance.similarity_search.return_value = []
        mock_embeddings_class.return_value = mock_embeddings_instance
        
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Test cases generated"
        
        with patch.object(TestCaseGenerator, '__init__', lambda self, provider: None):
            generator = TestCaseGenerator.__new__(TestCaseGenerator)
            generator.llm = mock_llm_instance
            generator.embeddings_service = mock_embeddings_instance
            generator.chain = mock_chain
            generator.template = "{requirement} {context}"
        
        # Test with special characters
        special_requirement = "Test <script>alert('xss')</script> & special chars: éñ中文"
        generator.generate_test_cases(special_requirement)
        
        # Verify the requirement is passed correctly
        call_args = mock_chain.invoke.call_args[0][0]
        assert special_requirement in call_args["requirement"]
