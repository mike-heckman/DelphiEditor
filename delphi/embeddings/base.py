from abc import ABC, abstractmethod
from typing import List, Optional

class Embeddings(ABC):
    """
    Abstract base class for embedding services.

    This class defines the interface for generating vector embeddings from text content.
    Concrete implementations should override the fetch method to call specific APIs.
    """

    def __init__(self, model: str, dimensions: int, query_task: str, document_task: str) -> None:
        """
        Initialize the embeddings service with model parameters.

        Args:
            model: The model identifier to use for embeddings
            dimensions: The dimensionality of the output vectors
            query_task: Task type identifier for query embeddings
            document_task: Task type identifier for document embeddings
        """
        self.model = model
        self.dimensions = dimensions
        self.query_task = query_task
        self.document_task = document_task

    def query(self, content: str) -> Optional[List[float]]:
        """
        Generate embeddings for query content.

        Args:
            content: Text content to embed

        Returns:
            List of float values representing the embedding vector, or None if failed
        """
        return self.fetch(content, self.query_task)

    def document(self, content: str) -> Optional[List[float]]:
        """
        Generate embeddings for document content.

        Args:
            content: Text content to embed

        Returns:
            List of float values representing the embedding vector, or None if failed
        """
        return self.fetch(content, self.document_task)

    def batch_document(self, batch_content: List[str]) -> Optional[List[List[float]]]:
        """
        Generate embeddings for multiple document contents simultaneously.

        Args:
            batch_content: List of text contents to embed

        Returns:
            List of a list of float values representing the embedding vectors, or None if failed
        """
        return self.fetch_batch(batch_content, self.document_task)

    @abstractmethod
    def fetch(self, content: str, task_type: str) -> Optional[List[float]]:
        """
        Fetch embeddings from the service.

        This method must be implemented by subclasses to call the specific embedding API.

        Args:
            content: Text content to embed
            task_type: Type of task (query or document)

        Returns:
            List of float values representing the embedding vector, or None if failed

        Raises:
            NotImplementedError: If the method is not implemented by a subclass
        """
        raise NotImplementedError("Subclasses must implement the fetch method")

    @abstractmethod
    def fetch_batch(self, batch_content: List[str], task_type: str) -> Optional[List[List[float]]]:
        """
        Fetch embeddings from the service.

        This method must be implemented by subclasses to call the specific embedding API.

        Args:
            content: Text content to embed
            task_type: Type of task (query or document)

        Returns:
            List of float values representing the embedding vector, or None if failed

        Raises:
            NotImplementedError: If the method is not implemented by a subclass
        """
        raise NotImplementedError("Subclasses must implement the fetch method")
