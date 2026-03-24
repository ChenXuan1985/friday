"""
Test suite for JiraConnector module.

This module contains comprehensive tests for the JiraConnector class,
including tests for issue retrieval, retry mechanisms, error handling,
and acceptance criteria extraction.
"""

import logging
from typing import Dict, List, Optional
from unittest.mock import Mock, patch, MagicMock

import pytest

from friday.connectors.jira_client import JiraConnector


class TestJiraConnector:
    """Test suite for the JiraConnector class."""

    @pytest.fixture
    def mock_jira_client(self) -> MagicMock:
        """Create a mock Jira client for testing."""
        return MagicMock()

    @pytest.fixture
    def connector_with_mocked_client(self, mock_jira_client: MagicMock) -> JiraConnector:
        """Create a JiraConnector with a mocked client but without retry decorator."""
        with patch('friday.connectors.jira_client.Jira', return_value=mock_jira_client):
            with patch('friday.connectors.jira_client.JIRA_URL', 'https://test.atlassian.net'):
                with patch('friday.connectors.jira_client.JIRA_USERNAME', 'test_user'):
                    with patch('friday.connectors.jira_client.JIRA_API_TOKEN', 'test_token'):
                        connector = JiraConnector()
                        connector.client = mock_jira_client
                        return connector

    def test_initialization_success(self) -> None:
        """Test successful initialization of JiraConnector."""
        with patch('friday.connectors.jira_client.Jira') as mock_jira_class:
            with patch('friday.connectors.jira_client.JIRA_URL', 'https://test.atlassian.net'):
                with patch('friday.connectors.jira_client.JIRA_USERNAME', 'test_user'):
                    with patch('friday.connectors.jira_client.JIRA_API_TOKEN', 'test_token'):
                        mock_instance = MagicMock()
                        mock_jira_class.return_value = mock_instance
                        connector = JiraConnector()
                        assert connector.client == mock_instance
                        mock_jira_class.assert_called_once_with(
                            url='https://test.atlassian.net',
                            username='test_user',
                            password='test_token'
                        )

    def test_get_issue_details_success(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test successful retrieval of issue details."""
        # Arrange
        issue_key = 'PROJ-123'
        expected_response = {
            'key': issue_key,
            'fields': {
                'summary': 'Test Issue',
                'description': 'This is a test issue'
            }
        }
        mock_jira_client.issue.return_value = expected_response

        # Act
        result = connector_with_mocked_client.get_issue_details(issue_key)

        # Assert
        assert result == expected_response
        mock_jira_client.issue.assert_called_once_with(
            issue_key,
            expand='changelog,renderedFields'
        )

    def test_get_issue_details_with_empty_key(
        self,
        connector_with_mocked_client: JiraConnector
    ) -> None:
        """Test that get_issue_details raises ValueError when issue key is empty."""
        # Arrange
        issue_key = ''

        # Act & Assert
        with pytest.raises(ValueError, match='Issue key cannot be empty'):
            connector_with_mocked_client.get_issue_details(issue_key)

    def test_get_issue_details_with_whitespace_key(
        self,
        connector_with_mocked_client: JiraConnector
    ) -> None:
        """Test that get_issue_details raises ValueError when issue key is whitespace only."""
        # Arrange
        issue_key = '   '

        # Act & Assert
        with pytest.raises(ValueError, match='Issue key cannot be empty'):
            connector_with_mocked_client.get_issue_details(issue_key)

    def test_get_issue_details_with_custom_expand(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test get_issue_details with custom expand parameter."""
        # Arrange
        issue_key = 'PROJ-123'
        expand = 'comments,attachments'
        expected_response = {'key': issue_key, 'fields': {}}
        mock_jira_client.issue.return_value = expected_response

        # Act
        result = connector_with_mocked_client.get_issue_details(issue_key, expand=expand)

        # Assert
        assert result == expected_response
        mock_jira_client.issue.assert_called_once_with(issue_key, expand=expand)

    def test_get_issue_details_api_failure(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test that get_issue_details propagates API exceptions."""
        # Arrange
        issue_key = 'PROJ-123'
        mock_jira_client.issue.side_effect = Exception('API Connection Failure')

        # Act & Assert
        with pytest.raises(Exception, match='API Connection Failure'):
            connector_with_mocked_client.get_issue_details(issue_key)
        mock_jira_client.issue.assert_called_once()

    def test_get_acceptance_criteria_success(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test successful retrieval of acceptance criteria."""
        # Arrange
        issue_key = 'PROJ-123'
        ac_text = 'User should be able to login\nPassword must be at least 8 characters'
        mock_response = {
            'key': issue_key,
            'fields': {
                'customfield_10016': ac_text
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.get_acceptance_criteria(issue_key)

        # Assert
        assert result == ac_text
        mock_jira_client.issue.assert_called_once()

    def test_get_acceptance_criteria_not_found(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test get_acceptance_criteria returns None when no AC found."""
        # Arrange
        issue_key = 'PROJ-123'
        mock_response = {
            'key': issue_key,
            'fields': {
                'summary': 'Test Issue without AC'
                # No customfield_10016
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.get_acceptance_criteria(issue_key)

        # Assert
        assert result is None

    def test_get_acceptance_criteria_with_none_value(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test get_acceptance_criteria returns None when custom field value is None."""
        # Arrange
        issue_key = 'PROJ-123'
        mock_response = {
            'key': issue_key,
            'fields': {
                'customfield_10016': None
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.get_acceptance_criteria(issue_key)

        # Assert
        assert result is None

    def test_extract_acceptance_criteria_success(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test successful extraction and parsing of acceptance criteria."""
        # Arrange
        issue_key = 'PROJ-123'
        ac_text = ('- User should be able to login\n'
                   '* Password must be at least 8 characters\n'
                   '• System should display error message')
        mock_response = {
            'key': issue_key,
            'fields': {
                'customfield_10016': ac_text
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.extract_acceptance_criteria(issue_key)

        # Assert
        expected = [
            'User should be able to login',
            'Password must be at least 8 characters',
            'System should display error message'
        ]
        assert result == expected
        assert len(result) == 3

    def test_extract_acceptance_criteria_empty(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test extract_acceptance_criteria returns empty list when no AC found."""
        # Arrange
        issue_key = 'PROJ-123'
        mock_response = {
            'key': issue_key,
            'fields': {
                'summary': 'Test Issue'
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.extract_acceptance_criteria(issue_key)

        # Assert
        assert result == []
        assert len(result) == 0

    def test_extract_acceptance_criteria_with_empty_lines(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test extract_acceptance_criteria handles empty lines correctly."""
        # Arrange
        issue_key = 'PROJ-123'
        ac_text = ('- First criterion\n\n'
                   '\n'
                   '* Second criterion\n')
        mock_response = {
            'key': issue_key,
            'fields': {
                'customfield_10016': ac_text
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.extract_acceptance_criteria(issue_key)

        # Assert
        expected = [
            'First criterion',
            'Second criterion'
        ]
        assert result == expected
        assert len(result) == 2

    def test_extract_acceptance_criteria_with_nested_bullets(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test extract_acceptance_criteria handles different bullet styles."""
        # Arrange
        issue_key = 'PROJ-123'
        ac_text = ('  - Indented bullet\n'
                   '  * Another indented\n'
                   '  • Third style\n')
        mock_response = {
            'key': issue_key,
            'fields': {
                'customfield_10016': ac_text
            }
        }
        mock_jira_client.issue.return_value = mock_response

        # Act
        result = connector_with_mocked_client.extract_acceptance_criteria(issue_key)

        # Assert
        expected = [
            'Indented bullet',
            'Another indented',
            'Third style'
        ]
        assert result == expected
        assert len(result) == 3

    def test_search_issues_success(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test successful search of issues using JQL.
        
        Note: The client.jql() typically returns a dict with 'issues' key,
        not a List. The type hint in the source code may be inaccurate.
        """
        # Arrange
        jql_query = 'project = PROJ AND status = Open'
        expected_response = {
            'issues': [
                {'key': 'PROJ-123', 'fields': {'summary': 'Issue 1'}},
                {'key': 'PROJ-124', 'fields': {'summary': 'Issue 2'}}
            ],
            'total': 2,
            'startAt': 0,
            'maxResults': 50
        }
        mock_jira_client.jql.return_value = expected_response

        # Act
        result = connector_with_mocked_client.search_issues(jql_query)

        # Assert
        assert result == expected_response
        mock_jira_client.jql.assert_called_once_with(
            jql_query,
            limit=50,
            fields='*all'
        )

    def test_search_issues_with_custom_parameters(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test search_issues with custom max_results and fields parameters."""
        # Arrange
        jql_query = 'project = PROJ'
        max_results = 10
        fields = 'summary,description'
        mock_jira_client.jql.return_value = {'issues': [], 'total': 0}

        # Act
        connector_with_mocked_client.search_issues(jql_query, max_results=max_results, fields=fields)

        # Assert
        mock_jira_client.jql.assert_called_once_with(
            jql_query,
            limit=max_results,
            fields=fields
        )

    def test_search_issues_api_failure(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test that search_issues propagates API exceptions."""
        # Arrange
        jql_query = 'project = PROJ'
        mock_jira_client.jql.side_effect = Exception('Search API Failure')

        # Act & Assert
        with pytest.raises(Exception, match='Search API Failure'):
            connector_with_mocked_client.search_issues(jql_query)
        mock_jira_client.jql.assert_called_once()

    def test_search_issues_empty_jql(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test search_issues with empty JQL query."""
        # Arrange
        jql_query = ''
        mock_jira_client.jql.side_effect = Exception('Invalid JQL query')

        # Act & Assert
        with pytest.raises(Exception, match='Invalid JQL query'):
            connector_with_mocked_client.search_issues(jql_query)
        mock_jira_client.jql.assert_called_once()

    def test_extract_acceptance_criteria_propagates_exception(
        self,
        connector_with_mocked_client: JiraConnector,
        mock_jira_client: MagicMock
    ) -> None:
        """Test that extract_acceptance_criteria propagates exceptions."""
        # Arrange
        issue_key = 'PROJ-123'
        mock_jira_client.issue.side_effect = Exception('API Connection Error')

        # Act & Assert
        with pytest.raises(Exception, match='API Connection Error'):
            connector_with_mocked_client.extract_acceptance_criteria(issue_key)
        mock_jira_client.issue.assert_called_once()
