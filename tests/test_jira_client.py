"""Tests for Jira client functionality with type-safe approach."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, TypedDict, cast
from unittest.mock import MagicMock, patch
import pytest


class JiraIssueFields(TypedDict, total=False):
    """Type definition for Jira issue fields."""
    summary: str
    description: str
    status: Dict[str, str]
    priority: Dict[str, str]
    issuetype: Dict[str, str]
    assignee: Dict[str, str]
    reporter: Dict[str, str]
    created: str
    updated: str
    customfield_10016: Optional[str]


class JiraIssue(TypedDict, total=False):
    """Type definition for Jira issue response."""
    key: str
    fields: JiraIssueFields


class JqlSearchResult(TypedDict, total=False):
    """Type definition for JQL search result."""
    issues: List[Dict[str, Any]]


@dataclass
class JiraTestConfig:
    """Test configuration for Jira connector tests."""
    url: str = "https://test.atlassian.net"
    username: str = "test@example.com"
    api_token: str = "test-token"


@dataclass
class MockIssueBuilder:
    """Builder for creating mock Jira issues with type safety."""
    key: str = "TEST-123"
    summary: str = "Test issue"
    description: str = "Test description"
    status: str = "Open"
    priority: str = "High"
    acceptance_criteria: Optional[str] = None

    def build(self) -> JiraIssue:
        """Build a JiraIssue dictionary with type safety."""
        issue: JiraIssue = {
            "key": self.key,
            "fields": {
                "summary": self.summary,
                "description": self.description,
                "status": {"name": self.status},
                "priority": {"name": self.priority},
                "issuetype": {"name": "Story"},
                "assignee": {"displayName": "Test User"},
                "reporter": {"displayName": "Reporter User"},
                "created": "2023-01-01T00:00:00.000+0000",
                "updated": "2023-01-02T00:00:00.000+0000",
            }
        }
        if self.acceptance_criteria is not None:
            issue["fields"]["customfield_10016"] = self.acceptance_criteria
        return issue


class JiraClientProtocol(Protocol):
    """Protocol defining the Jira client interface."""
    def issue(self, issue_key: str, expand: str = ...) -> Dict[str, Any]: ...
    def jql(self, jql_query: str, limit: int = ..., fields: str = ...) -> Dict[str, Any]: ...


mock_jira_class = MagicMock()
sys.modules["atlassian"] = MagicMock()
sys.modules["atlassian"].Jira = mock_jira_class
sys.modules["retrying"] = MagicMock()
sys.modules["retrying"].retry = lambda **kwargs: lambda f: f

from friday.connectors.jira_client import JiraConnector


@pytest.fixture
def jira_config() -> JiraTestConfig:
    """Provide type-safe test configuration."""
    return JiraTestConfig()


@pytest.fixture
def mock_jira() -> MagicMock:
    """Provide a fresh mock Jira instance."""
    mock_jira_class.reset_mock()
    mock_jira_class.side_effect = None
    return mock_jira_class


@pytest.fixture
def issue_builder() -> MockIssueBuilder:
    """Provide an issue builder instance."""
    return MockIssueBuilder()


def create_patched_connector(config: JiraTestConfig, mock_jira: MagicMock) -> JiraConnector:
    """Create a JiraConnector with patched configuration."""
    mock_instance = MagicMock(spec=JiraClientProtocol)
    mock_jira.return_value = mock_instance

    with patch("friday.connectors.jira_client.JIRA_URL", config.url), \
         patch("friday.connectors.jira_client.JIRA_USERNAME", config.username), \
         patch("friday.connectors.jira_client.JIRA_API_TOKEN", config.api_token):
        return JiraConnector()


class TestJiraConnector:
    """Test JiraConnector class functionality with type-safe approach."""

    def test_init(self, jira_config: JiraTestConfig, mock_jira: MagicMock) -> None:
        """Test JiraConnector initialization."""
        mock_instance = MagicMock()
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

        mock_jira.assert_called_once_with(
            url=jira_config.url,
            username=jira_config.username,
            password=jira_config.api_token
        )
        assert connector.client == mock_instance

    def test_get_issue_success(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock,
        issue_builder: MockIssueBuilder
    ) -> None:
        """Test successful issue retrieval."""
        expected_issue: JiraIssue = issue_builder.build()
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Dict[str, Any] = connector.get_issue_details("TEST-123")

        mock_instance.issue.assert_called_once_with(
            "TEST-123", expand="changelog,renderedFields"
        )
        assert result == expected_issue

    def test_get_issue_with_custom_expand(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test issue retrieval with custom expand parameter."""
        expected_issue: JiraIssue = {"key": "TEST-456", "fields": {}}
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Dict[str, Any] = connector.get_issue_details("TEST-456", expand="transitions")

        mock_instance.issue.assert_called_once_with("TEST-456", expand="transitions")
        assert result == expected_issue

    def test_get_issue_empty_key_raises_error(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test that empty issue key raises ValueError."""
        mock_instance = MagicMock()
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(ValueError, match="Issue key cannot be empty"):
                connector.get_issue_details("")

    def test_get_issue_none_key_raises_error(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test that None issue key raises ValueError."""
        mock_instance = MagicMock()
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(ValueError, match="Issue key cannot be empty"):
                connector.get_issue_details(None)

    def test_get_issue_not_found(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test issue not found scenario."""
        mock_instance = MagicMock()
        mock_instance.issue.side_effect = Exception("Issue not found")
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(Exception, match="Issue not found"):
                connector.get_issue_details("NONEXISTENT-123")

    def test_get_issue_network_timeout(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test network timeout scenario."""
        mock_instance = MagicMock()
        mock_instance.issue.side_effect = Exception("Connection timed out")
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(Exception, match="Connection timed out"):
                connector.get_issue_details("TEST-123")

    def test_get_issue_authentication_error(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test authentication error scenario."""
        mock_instance = MagicMock()
        mock_instance.issue.side_effect = Exception("Authentication failed")
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(Exception, match="Authentication failed"):
                connector.get_issue_details("TEST-123")


class TestAcceptanceCriteria:
    """Test acceptance criteria extraction functionality with type safety."""

    def test_extract_acceptance_criteria(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock,
        issue_builder: MockIssueBuilder
    ) -> None:
        """Test acceptance criteria extraction."""
        acceptance_text: str = """User can enter username and password
System validates credentials
User is redirected to dashboard on success
Error message shown on failure"""
        
        issue_builder.acceptance_criteria = acceptance_text
        expected_issue: JiraIssue = issue_builder.build()
        
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            criteria: List[str] = connector.extract_acceptance_criteria("TEST-123")

        assert "User can enter username and password" in criteria
        assert "System validates credentials" in criteria
        assert "Error message shown on failure" in criteria

    def test_extract_acceptance_criteria_with_bullet_points(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock,
        issue_builder: MockIssueBuilder
    ) -> None:
        """Test acceptance criteria extraction with bullet points."""
        acceptance_text: str = """• User can login with valid credentials
- System shows error for invalid credentials
* Session expires after 30 minutes"""
        
        issue_builder.acceptance_criteria = acceptance_text
        expected_issue: JiraIssue = issue_builder.build()
        
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            criteria: List[str] = connector.extract_acceptance_criteria("TEST-123")

        assert "User can login with valid credentials" in criteria
        assert "System shows error for invalid credentials" in criteria
        assert "Session expires after 30 minutes" in criteria

    def test_extract_acceptance_criteria_no_criteria(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test acceptance criteria extraction when none exist."""
        expected_issue: JiraIssue = {"key": "TEST-123", "fields": {"customfield_10016": None}}
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            criteria: List[str] = connector.extract_acceptance_criteria("TEST-123")

        assert isinstance(criteria, list)
        assert criteria == []

    def test_extract_acceptance_criteria_empty_description(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test acceptance criteria extraction with empty description."""
        expected_issue: JiraIssue = {"key": "TEST-123", "fields": {"customfield_10016": ""}}
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            criteria: List[str] = connector.extract_acceptance_criteria("TEST-123")

        assert criteria == []

    def test_extract_acceptance_criteria_whitespace_only(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test acceptance criteria extraction with whitespace only."""
        expected_issue: JiraIssue = {"key": "TEST-123", "fields": {"customfield_10016": "   \n\n   \t  "}}
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            criteria: List[str] = connector.extract_acceptance_criteria("TEST-123")

        assert criteria == []

    def test_get_acceptance_criteria_success(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test get_acceptance_criteria method returns raw value."""
        expected_issue: JiraIssue = {
            "key": "TEST-123",
            "fields": {"customfield_10016": "Raw acceptance criteria text"}
        }
        mock_instance = MagicMock()
        mock_instance.issue.return_value = expected_issue
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Optional[str] = connector.get_acceptance_criteria("TEST-123")

        assert result == "Raw acceptance criteria text"


class TestJqlSearch:
    """Test JQL search functionality with type safety."""

    def test_search_issues_success(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test successful JQL search."""
        expected_result: JqlSearchResult = {
            "issues": [
                {"key": "TEST-1", "fields": {"summary": "Issue 1"}},
                {"key": "TEST-2", "fields": {"summary": "Issue 2"}},
            ]
        }
        mock_instance = MagicMock()
        mock_instance.jql.return_value = expected_result
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Dict[str, Any] = connector.search_issues("project = TEST")

        mock_instance.jql.assert_called_once_with(
            "project = TEST", limit=50, fields="*all"
        )
        assert result == expected_result

    def test_search_issues_with_custom_params(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test JQL search with custom parameters."""
        expected_result: JqlSearchResult = {"issues": []}
        mock_instance = MagicMock()
        mock_instance.jql.return_value = expected_result
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Dict[str, Any] = connector.search_issues(
                "project = TEST AND status = Open",
                max_results=100,
                fields="summary,status"
            )

        mock_instance.jql.assert_called_once_with(
            "project = TEST AND status = Open",
            limit=100,
            fields="summary,status"
        )
        assert result == expected_result

    def test_search_issues_empty_result(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test JQL search with no results."""
        expected_result: JqlSearchResult = {"issues": []}
        mock_instance = MagicMock()
        mock_instance.jql.return_value = expected_result
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()
            result: Dict[str, Any] = connector.search_issues("project = NONEXISTENT")

        assert result == {"issues": []}

    def test_search_issues_invalid_jql(
        self,
        jira_config: JiraTestConfig,
        mock_jira: MagicMock
    ) -> None:
        """Test JQL search with invalid query."""
        mock_instance = MagicMock()
        mock_instance.jql.side_effect = Exception("Invalid JQL query")
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", jira_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", jira_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", jira_config.api_token):
            connector = JiraConnector()

            with pytest.raises(Exception, match="Invalid JQL query"):
                connector.search_issues("invalid jql syntax")


class TestJiraConnectorConfiguration:
    """Test Jira connector configuration scenarios with type safety."""

    def test_missing_environment_variables(self, mock_jira: MagicMock) -> None:
        """Test behavior when environment variables are missing."""
        mock_instance = MagicMock()
        mock_jira.return_value = mock_instance

        with patch("friday.connectors.jira_client.JIRA_URL", None), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", None), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", None):
            connector = JiraConnector()
            assert connector.client is not None

    def test_connection_error(self, mock_jira: MagicMock) -> None:
        """Test connection error handling."""
        mock_jira.side_effect = Exception("Connection failed")

        with patch("friday.connectors.jira_client.JIRA_URL", "https://invalid.atlassian.net"), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", "test@example.com"), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", "invalid-token"):
            with pytest.raises(Exception, match="Connection failed"):
                JiraConnector()

    def test_special_characters_in_credentials(self, mock_jira: MagicMock) -> None:
        """Test handling of special characters in credentials."""
        mock_instance = MagicMock()
        mock_jira.return_value = mock_instance

        special_config = JiraTestConfig(
            url="https://test.atlassian.net",
            username="user+test@example.com",
            api_token="token-with-special-chars!@#$%"
        )

        with patch("friday.connectors.jira_client.JIRA_URL", special_config.url), \
             patch("friday.connectors.jira_client.JIRA_USERNAME", special_config.username), \
             patch("friday.connectors.jira_client.JIRA_API_TOKEN", special_config.api_token):
            connector = JiraConnector()

        mock_jira.assert_called_once_with(
            url=special_config.url,
            username=special_config.username,
            password=special_config.api_token
        )
        assert connector.client == mock_instance
