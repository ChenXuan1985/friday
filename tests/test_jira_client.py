"""Tests for Jira client functionality."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from friday.connectors.jira_client import JiraConnector


class TestJiraConnector:
    """Test JiraConnector class functionality."""

    @patch("friday.connectors.jira_client.Jira")
    def test_init(self, mock_jira_class):
        """Test JiraConnector initialization."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            mock_jira_class.assert_called_once_with(
                url="https://test.atlassian.net",
                username="test@example.com",
                password="test-token"
            )
            assert connector.client == mock_jira_instance

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_success(self, mock_jira_class):
        """Test successful issue retrieval."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        # Mock issue data
        mock_issue = {
            "key": "TEST-123",
            "fields": {
                "summary": "Test issue",
                "description": "Test description",
                "status": {"name": "Open"},
                "priority": {"name": "High"},
                "issuetype": {"name": "Story"},
                "assignee": {"displayName": "Test User"},
                "reporter": {"displayName": "Reporter User"},
                "created": "2023-01-01T00:00:00.000+0000",
                "updated": "2023-01-02T00:00:00.000+0000"
            }
        }
        mock_jira_instance.issue.return_value = mock_issue
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.get_issue_details("TEST-123")

            mock_jira_instance.issue.assert_called_once_with("TEST-123", expand="changelog,renderedFields")
            assert result == mock_issue

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_not_found(self, mock_jira_class):
        """Test issue not found scenario."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        mock_jira_instance.issue.side_effect = Exception("Issue not found")
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()

            with pytest.raises(Exception, match="Issue not found"):
                connector.get_issue_details("NONEXISTENT-123")

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_empty_key(self, mock_jira_class):
        """Test get_issue_details with empty issue key."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            with pytest.raises(ValueError, match="Issue key cannot be empty"):
                connector.get_issue_details("")

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_retry_mechanism(self, mock_jira_class):
        """Test retry mechanism on temporary failures."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        # Fail twice, then succeed
        mock_jira_instance.issue.side_effect = [
            Exception("Connection timeout"),
            Exception("Connection timeout"),
            {"key": "TEST-123", "fields": {"summary": "Test"}}
        ]
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.get_issue_details("TEST-123")
            
            # Should have been called 3 times (2 failures + 1 success)
            assert mock_jira_instance.issue.call_count == 3
            assert result["key"] == "TEST-123"

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_retry_exhausted(self, mock_jira_class):
        """Test retry mechanism when all retries are exhausted."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        # Always fail
        mock_jira_instance.issue.side_effect = Exception("Persistent connection error")
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            with pytest.raises(Exception, match="Persistent connection error"):
                connector.get_issue_details("TEST-123")
            
            # Should have been called 3 times (initial + 2 retries)
            assert mock_jira_instance.issue.call_count == 3

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria(self, mock_jira_class):
        """Test acceptance criteria extraction."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        # Mock issue with acceptance criteria in custom field
        mock_issue = {
            "fields": {
                "customfield_10016": """User can enter username and password
System validates credentials
User is redirected to dashboard on success
Error message shown on failure"""
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            assert "User can enter username and password" in criteria
            assert "System validates credentials" in criteria
            assert "Error message shown on failure" in criteria

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria_with_bullets(self, mock_jira_class):
        """Test acceptance criteria extraction with various bullet formats."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        # Mock issue with various bullet formats
        mock_issue = {
            "fields": {
                "customfield_10016": """• Bullet point 1
- Dash bullet 2
* Asterisk bullet 3
Regular line 4"""
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            assert len(criteria) == 4
            assert "Bullet point 1" in criteria
            assert "Dash bullet 2" in criteria
            assert "Asterisk bullet 3" in criteria
            assert "Regular line 4" in criteria

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria_no_criteria(self, mock_jira_class):
        """Test acceptance criteria extraction when none exist."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        # Mock issue without acceptance criteria
        mock_issue = {
            "fields": {
                "customfield_10016": None
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            # Should return empty list
            assert isinstance(criteria, list)
            assert criteria == []

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria_empty_description(self, mock_jira_class):
        """Test acceptance criteria extraction with empty description."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        # Mock issue with empty acceptance criteria field
        mock_issue = {
            "fields": {
                "customfield_10016": ""
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            # Should handle empty string gracefully
            assert criteria == []

    @patch("friday.connectors.jira_client.Jira")
    def test_get_acceptance_criteria_success(self, mock_jira_class):
        """Test get_acceptance_criteria method success."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        mock_issue = {
            "fields": {
                "customfield_10016": "Acceptance criteria text"
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.get_acceptance_criteria("TEST-123")

            assert result == "Acceptance criteria text"

    @patch("friday.connectors.jira_client.Jira")
    def test_search_issues_success(self, mock_jira_class):
        """Test successful JQL search."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        mock_issues = [
            {"key": "TEST-1", "fields": {"summary": "Issue 1"}},
            {"key": "TEST-2", "fields": {"summary": "Issue 2"}}
        ]
        mock_jira_instance.jql.return_value = mock_issues

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.search_issues("project = TEST", max_results=10)

            mock_jira_instance.jql.assert_called_once_with(
                "project = TEST", limit=10, fields="*all"
            )
            assert len(result) == 2
            assert result[0]["key"] == "TEST-1"

    @patch("friday.connectors.jira_client.Jira")
    def test_search_issues_error(self, mock_jira_class):
        """Test JQL search error handling."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        mock_jira_instance.jql.side_effect = Exception("JQL syntax error")

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()

            with pytest.raises(Exception, match="JQL syntax error"):
                connector.search_issues("invalid jql")


class TestJiraConnectorAsync:
    """Test JiraConnector async functionality."""

    @patch("friday.connectors.jira_client.Jira")
    async def test_async_get_issue(self, mock_jira_class):
        """Test async issue retrieval."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_issue = {
            "key": "TEST-123",
            "fields": {
                "summary": "Async test issue",
                "description": "Test description"
            }
        }
        mock_jira_instance.issue.return_value = mock_issue
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            # Run synchronous method in async context
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, connector.get_issue_details, "TEST-123")
            
            assert result["key"] == "TEST-123"
            assert result["fields"]["summary"] == "Async test issue"

    @patch("friday.connectors.jira_client.Jira")
    async def test_async_search_issues(self, mock_jira_class):
        """Test async JQL search."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_issues = [
            {"key": "TEST-1", "fields": {"summary": "Issue 1"}},
            {"key": "TEST-2", "fields": {"summary": "Issue 2"}},
            {"key": "TEST-3", "fields": {"summary": "Issue 3"}}
        ]
        mock_jira_instance.jql.return_value = mock_issues
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, 
                lambda: connector.search_issues("project = TEST", max_results=50)
            )
            
            assert len(result) == 3

    @patch("friday.connectors.jira_client.Jira")
    async def test_async_multiple_operations(self, mock_jira_class):
        """Test multiple async operations concurrently."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_issues = {
            "TEST-1": {"key": "TEST-1", "fields": {"summary": "Issue 1"}},
            "TEST-2": {"key": "TEST-2", "fields": {"summary": "Issue 2"}},
            "TEST-3": {"key": "TEST-3", "fields": {"summary": "Issue 3"}}
        }
        
        def mock_issue_side_effect(issue_key, **kwargs):
            return mock_issues.get(issue_key, {"key": issue_key, "fields": {}})
        
        mock_jira_instance.issue.side_effect = mock_issue_side_effect
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            # Run multiple operations concurrently
            loop = asyncio.get_event_loop()
            tasks = [
                loop.run_in_executor(None, connector.get_issue_details, f"TEST-{i}")
                for i in range(1, 4)
            ]
            results = await asyncio.gather(*tasks)
            
            assert len(results) == 3
            assert all(r["key"].startswith("TEST-") for r in results)

    @patch("friday.connectors.jira_client.Jira")
    async def test_async_with_retry(self, mock_jira_class):
        """Test async operation with retry mechanism."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        # Fail once, then succeed
        call_count = 0
        def mock_with_retry(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise Exception("Temporary error")
            return {"key": "TEST-123", "fields": {"summary": "Success"}}
        
        mock_jira_instance.issue.side_effect = mock_with_retry
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, connector.get_issue_details, "TEST-123")
            
            assert result["fields"]["summary"] == "Success"


class TestJiraConnectorConfiguration:
    """Test Jira connector configuration scenarios."""

    @patch("friday.connectors.jira_client.Jira")
    def test_missing_environment_variables(self, mock_jira_class):
        """Test behavior when environment variables are missing."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises((KeyError, ValueError)):
                JiraConnector()

    @patch("friday.connectors.jira_client.Jira")
    def test_connection_error(self, mock_jira_class):
        """Test connection error handling."""
        mock_jira_class.side_effect = Exception("Connection failed")
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://invalid.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "invalid-token"
        }):
            with pytest.raises(Exception, match="Connection failed"):
                JiraConnector()

    @patch("friday.connectors.jira_client.Jira")
    def test_custom_expand_parameter(self, mock_jira_class):
        """Test get_issue_details with custom expand parameter."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_issue = {"key": "TEST-123", "fields": {}}
        mock_jira_instance.issue.return_value = mock_issue
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            connector.get_issue_details("TEST-123", expand="renderedFields")
            
            mock_jira_instance.issue.assert_called_once_with(
                "TEST-123", expand="renderedFields"
            )

    @patch("friday.connectors.jira_client.Jira")
    def test_search_issues_custom_fields(self, mock_jira_class):
        """Test search with custom fields parameter."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_jira_instance.jql.return_value = []
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            connector.search_issues(
                "project = TEST", 
                max_results=25, 
                fields="summary,status,assignee"
            )
            
            mock_jira_instance.jql.assert_called_once_with(
                "project = TEST", limit=25, fields="summary,status,assignee"
            )


class TestJiraConnectorEdgeCases:
    """Test edge cases and boundary conditions."""

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria_whitespace_only(self, mock_jira_class):
        """Test acceptance criteria with whitespace-only content."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        mock_issue = {
            "fields": {
                "customfield_10016": "   \n\t  \n   "
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            # Should return empty list for whitespace-only content
            assert criteria == []

    @patch("friday.connectors.jira_client.Jira")
    def test_extract_acceptance_criteria_single_line(self, mock_jira_class):
        """Test acceptance criteria with single line."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance

        mock_issue = {
            "fields": {
                "customfield_10016": "Single acceptance criterion"
            }
        }
        mock_jira_instance.issue.return_value = mock_issue

        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            criteria = connector.extract_acceptance_criteria("TEST-123")

            assert len(criteria) == 1
            assert criteria[0] == "Single acceptance criterion"

    @patch("friday.connectors.jira_client.Jira")
    def test_get_issue_with_special_characters(self, mock_jira_class):
        """Test issue key with special characters."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_issue = {
            "key": "PROJ-123",
            "fields": {
                "summary": "Issue with special chars: éñ中文 🚀",
                "description": "Description with <script>alert('test')</script>"
            }
        }
        mock_jira_instance.issue.return_value = mock_issue
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.get_issue_details("PROJ-123")
            
            assert "éñ中文" in result["fields"]["summary"]
            assert result["key"] == "PROJ-123"

    @patch("friday.connectors.jira_client.Jira")
    def test_search_issues_empty_result(self, mock_jira_class):
        """Test search returning empty results."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        
        mock_jira_instance.jql.return_value = []
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            result = connector.search_issues("project = EMPTY")
            
            assert result == []
            assert isinstance(result, list)

    @patch("friday.connectors.jira_client.Jira")
    def test_get_acceptance_criteria_exception_handling(self, mock_jira_class):
        """Test exception handling in get_acceptance_criteria."""
        mock_jira_instance = MagicMock()
        mock_jira_class.return_value = mock_jira_instance
        mock_jira_instance.issue.side_effect = Exception("API Error")
        
        with patch.dict("os.environ", {
            "JIRA_URL": "https://test.atlassian.net",
            "JIRA_USERNAME": "test@example.com",
            "JIRA_API_TOKEN": "test-token"
        }):
            connector = JiraConnector()
            
            with pytest.raises(Exception, match="API Error"):
                connector.get_acceptance_criteria("TEST-123")
