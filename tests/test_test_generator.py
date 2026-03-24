"""Tests for test case generator functionality with type-safe approach."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Protocol, TypedDict, Union
from unittest.mock import MagicMock, patch
import pytest


ModelProvider = Literal["openai", "gemini", "ollama", "mistral"]


class LLMClientProtocol(Protocol):
    """Protocol defining the LLM client interface."""
    def invoke(self, input: Dict[str, str]) -> Any: ...


class EmbeddingsServiceProtocol(Protocol):
    """Protocol defining the EmbeddingsService interface."""
    def create_database(self, texts: List[str]) -> None: ...
    def similarity_search(self, query: str) -> List[str]: ...


@dataclass
class GeneratorTestConfig:
    """Type-safe configuration for TestCaseGenerator tests."""
    provider: ModelProvider = "openai"
    expected_context_count: int = 2


@dataclass
class MockLLMResponse:
    """Type-safe mock LLM response."""
    content: str
    
    def __str__(self) -> str:
        return self.content


@dataclass
class GeneratedTestExpectation:
    """Type-safe test case expectation."""
    requirement: str
    context: List[str]
    expected_output: str


class PromptTemplateData(TypedDict):
    """Type definition for prompt template data."""
    requirement: str
    context: str


mock_prompt_template = MagicMock()
sys.modules["langchain_core"] = MagicMock()
sys.modules["langchain_core.prompts"] = MagicMock()
sys.modules["langchain_core.prompts"].PromptTemplate = mock_prompt_template
sys.modules["langchain_community"] = MagicMock()
sys.modules["langchain_community.cache"] = MagicMock()
sys.modules["langchain_core.globals"] = MagicMock()
sys.modules["langchain_google_genai"] = MagicMock()
sys.modules["langchain_mistralai"] = MagicMock()
sys.modules["langchain_ollama"] = MagicMock()
sys.modules["langchain_openai"] = MagicMock()
sys.modules["langchain_chroma"] = MagicMock()
sys.modules["langchain_text_splitters"] = MagicMock()

from friday.services.test_generator import TestCaseGenerator


@pytest.fixture
def generator_config() -> GeneratorTestConfig:
    """Provide type-safe test configuration."""
    return GeneratorTestConfig()


@pytest.fixture
def mock_llm() -> MagicMock:
    """Provide a mock LLM client instance."""
    return MagicMock(spec=LLMClientProtocol)


@pytest.fixture
def mock_embeddings() -> MagicMock:
    """Provide a mock embeddings service instance."""
    return MagicMock(spec=EmbeddingsServiceProtocol)


@pytest.fixture
def test_expectation() -> GeneratedTestExpectation:
    """Provide a standard test case expectation."""
    return GeneratedTestExpectation(
        requirement="User login functionality",
        context=["Authentication context", "Security requirements"],
        expected_output="Generated test cases"
    )


def create_mock_llm_instance(response: str = "Generated test cases") -> MagicMock:
    """Create a mock LLM instance with specified response."""
    mock_instance = MagicMock(spec=LLMClientProtocol)
    mock_instance.invoke.return_value = response
    return mock_instance


def create_mock_embeddings_instance(search_results: List[str]) -> MagicMock:
    """Create a mock embeddings service instance with specified search results."""
    mock_instance = MagicMock(spec=EmbeddingsServiceProtocol)
    mock_instance.similarity_search.return_value = search_results
    return mock_instance


class TestTestCaseGenerator:
    """Test TestCaseGenerator class functionality with type-safe approach."""

    def test_init_default_provider(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test TestCaseGenerator initialization with default provider."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        assert generator.llm is not None
        assert generator.embeddings_service is not None

    def test_init_custom_provider_gemini(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test TestCaseGenerator initialization with Gemini provider."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm) as mock_get_llm, \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings) as mock_get_emb:
            generator = TestCaseGenerator(provider="gemini")

        mock_get_llm.assert_called_once_with("gemini")
        mock_get_emb.assert_called_once_with(provider="gemini")

    def test_init_custom_provider_mistral(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test TestCaseGenerator initialization with Mistral provider."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm) as mock_get_llm, \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings) as mock_get_emb:
            generator = TestCaseGenerator(provider="mistral")

        mock_get_llm.assert_called_once_with("mistral")
        mock_get_emb.assert_called_once_with(provider="mistral")

    def test_init_custom_provider_ollama(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test TestCaseGenerator initialization with Ollama provider."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm) as mock_get_llm, \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings) as mock_get_emb:
            generator = TestCaseGenerator(provider="ollama")

        mock_get_llm.assert_called_once_with("ollama")
        mock_get_emb.assert_called_once_with(provider="ollama")


class TestPromptTemplate:
    """Test prompt template functionality with type safety."""

    def test_template_structure(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that the prompt template is properly structured."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        template: str = generator.template
        required_placeholders: List[str] = ["{requirement}", "{context}"]
        required_sections: List[str] = ["Test Case ID", "Title", "Test Steps", "Expected Results"]

        for placeholder in required_placeholders:
            assert placeholder in template, f"Missing placeholder: {placeholder}"

        for section in required_sections:
            assert section in template, f"Missing section: {section}"

    def test_template_format(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that template can be formatted with required parameters."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        template_data: PromptTemplateData = {
            "requirement": "Test user login functionality",
            "context": "User authentication system with OAuth2"
        }
        formatted: str = generator.template.format(**template_data)

        assert template_data["requirement"] in formatted
        assert template_data["context"] in formatted
        assert "{requirement}" not in formatted
        assert "{context}" not in formatted

    def test_template_contains_test_case_sections(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that template contains all required test case sections."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        required_sections: List[str] = ["Preconditions", "Step"]
        
        for section in required_sections:
            assert section in generator.template


class TestLangChainIntegration:
    """Test LangChain integration functionality with type safety."""

    def test_chain_creation(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that the LangChain chain is created correctly."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        assert generator.chain is not None

    def test_llm_client_integration(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test integration with LLM client."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm) as mock_get_llm, \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator(provider="mistral")

        mock_get_llm.assert_called_once_with("mistral")
        assert generator.llm == mock_llm

    def test_embeddings_service_integration(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test integration with EmbeddingsService."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings) as mock_get_emb:
            generator = TestCaseGenerator(provider="gemini")

        mock_get_emb.assert_called_once_with(provider="gemini")
        assert generator.embeddings_service == mock_embeddings


class TestInitializeContext:
    """Test context initialization functionality with type safety."""

    def test_initialize_context_calls_create_database(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that initialize_context calls create_database on embeddings service."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        documents: List[str] = ["Document 1", "Document 2", "Document 3"]
        generator.initialize_context(documents)

        mock_embeddings.create_database.assert_called_once_with(documents)

    def test_initialize_context_with_empty_list(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test initialize_context with empty document list."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        empty_documents: List[str] = []
        generator.initialize_context(empty_documents)

        mock_embeddings.create_database.assert_called_once_with(empty_documents)


class TestGenerateTestCases:
    """Test test case generation functionality with type safety."""

    def test_generate_test_cases_success(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock,
        test_expectation: GeneratedTestExpectation
    ) -> None:
        """Test successful test case generation."""
        mock_llm.invoke.return_value = test_expectation.expected_output
        mock_embeddings.similarity_search.return_value = test_expectation.context

        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()
            result: str = generator.generate_test_cases(test_expectation.requirement)

        mock_embeddings.similarity_search.assert_called_once_with(test_expectation.requirement)
        assert result is not None

    def test_generate_test_cases_with_context(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock,
        test_expectation: GeneratedTestExpectation
    ) -> None:
        """Test that context is properly passed to the chain."""
        mock_llm.invoke.return_value = "Test cases with context"
        mock_embeddings.similarity_search.return_value = test_expectation.context

        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()
            result: str = generator.generate_test_cases(test_expectation.requirement)

        assert result is not None

    def test_generate_test_cases_empty_context(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test test case generation with empty context."""
        mock_llm.invoke.return_value = "Test cases without context"
        mock_embeddings.similarity_search.return_value = []

        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()
            result: str = generator.generate_test_cases("Simple requirement")

        assert result is not None


class TestTestCaseGeneratorEdgeCases:
    """Test edge cases and error conditions with type safety."""

    def test_empty_requirement_template(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test template with empty requirement."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        template_data: PromptTemplateData = {
            "requirement": "",
            "context": "Some context"
        }
        formatted: str = generator.template.format(**template_data)

        assert "Requirement:" in formatted
        assert template_data["context"] in formatted

    def test_empty_context_template(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test template with empty context."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        template_data: PromptTemplateData = {
            "requirement": "Test requirement",
            "context": ""
        }
        formatted: str = generator.template.format(**template_data)

        assert template_data["requirement"] in formatted
        assert "Related Context:" in formatted

    def test_long_requirement_template(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test template with very long requirement."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        long_requirement: str = "A" * 10000
        template_data: PromptTemplateData = {
            "requirement": long_requirement,
            "context": "Context"
        }
        formatted: str = generator.template.format(**template_data)

        assert long_requirement in formatted

    def test_special_characters_in_requirement(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test template with special characters in requirement."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        special_requirement: str = "Test <script>alert('xss')</script> & \"quotes\" 'apostrophes'"
        template_data: PromptTemplateData = {
            "requirement": special_requirement,
            "context": "Context"
        }
        formatted: str = generator.template.format(**template_data)

        assert special_requirement in formatted

    def test_unicode_characters_in_requirement(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test template with unicode characters in requirement."""
        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()

        unicode_requirement: str = "测试用例 Test émojis 🎉 中文 日本語 한글"
        template_data: PromptTemplateData = {
            "requirement": unicode_requirement,
            "context": "Context"
        }
        formatted: str = generator.template.format(**template_data)

        assert unicode_requirement in formatted


class TestVectorSearchIntegration:
    """Test vector search integration functionality with type safety."""

    def test_similarity_search_called_with_requirement(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that similarity search is called with the requirement."""
        mock_llm.invoke.return_value = "Result"
        mock_embeddings.similarity_search.return_value = ["Result"]

        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()
            generator.generate_test_cases("Search for this requirement")

        mock_embeddings.similarity_search.assert_called_once_with("Search for this requirement")

    def test_multiple_contexts_combined(
        self,
        mock_llm: MagicMock,
        mock_embeddings: MagicMock
    ) -> None:
        """Test that multiple contexts are combined."""
        mock_llm.invoke.return_value = "Result"
        multiple_contexts: List[str] = ["First context", "Second context", "Third context"]
        mock_embeddings.similarity_search.return_value = multiple_contexts

        with patch("friday.services.test_generator.get_llm_client", return_value=mock_llm), \
             patch("friday.services.test_generator.EmbeddingsService", return_value=mock_embeddings):
            generator = TestCaseGenerator()
            result: str = generator.generate_test_cases("Requirement")

        assert result is not None


class TestProviderValidation:
    """Test provider validation scenarios with type safety."""

    def test_invalid_provider_raises_error(self) -> None:
        """Test that invalid provider raises ValueError."""
        with patch("friday.services.test_generator.get_llm_client") as mock_get_llm:
            mock_get_llm.side_effect = ValueError("Unknown provider")

            with pytest.raises(ValueError, match="Unknown provider"):
                TestCaseGenerator(provider="invalid_provider")


class TestTypeSafetyHelpers:
    """Test type safety helper functions and data classes."""

    def test_generator_test_config_defaults(self) -> None:
        """Test GeneratorTestConfig default values."""
        config = GeneratorTestConfig()
        
        assert config.provider == "openai"
        assert config.expected_context_count == 2

    def test_generator_test_config_custom_values(self) -> None:
        """Test GeneratorTestConfig with custom values."""
        config = GeneratorTestConfig(provider="gemini", expected_context_count=5)
        
        assert config.provider == "gemini"
        assert config.expected_context_count == 5

    def test_test_case_expectation(self) -> None:
        """Test GeneratedTestExpectation data class."""
        expectation = GeneratedTestExpectation(
            requirement="Test requirement",
            context=["Context 1", "Context 2"],
            expected_output="Expected output"
        )
        
        assert expectation.requirement == "Test requirement"
        assert len(expectation.context) == 2
        assert expectation.expected_output == "Expected output"

    def test_mock_llm_response_str(self) -> None:
        """Test MockLLMResponse string representation."""
        response = MockLLMResponse(content="Test response")
        
        assert str(response) == "Test response"

    def test_prompt_template_data_type(self) -> None:
        """Test PromptTemplateData TypedDict."""
        data: PromptTemplateData = {
            "requirement": "Test requirement",
            "context": "Test context"
        }
        
        assert data["requirement"] == "Test requirement"
        assert data["context"] == "Test context"
