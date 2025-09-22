import datetime
import logging
import uuid

from chromadb import HttpClient, ClientAPI, Collection
from langchain.text_splitter import MarkdownTextSplitter
from typing import Any, Dict, List, Optional, Tuple

from .embeddings import Embeddings
from .filehandler import FileHandler, FileHandlerError

logger = logging.getLogger("document")

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 0
DEFAULT_SPLITTER = "langchain.text_splitter.MarkdownTextSplitter"

class Const:
    # General Metadata Key
    MODIFIED_AT = "modified_at"

    # Chunk Metadata Keys
    PREV_ID = "prev_id"
    NEXT_ID = "next_id"
    DIRTY = "dirty"

    # Only used for dirty chunks
    OLD_NEXT_ID = "old_next_id"
    OLD_PREV_ID = "old_prev_id"
    REPLACE_ID = "replace_id"

    # Document Metadata Keys
    STATE = "state"
    FIRST_ID = "first_id"
    LAST_ID = "last_id"
    FILENAME = "filename"
    ENCODING = "encoding"
    CLEANED_AT = "cleaned_at"
    LOADED_AT = "loaded_at"
    FILE_SIZE = "file_size"

    # Document states
    LOADING = "LOADING"
    READY = "READY"


class Document(object):
    """
    Document class handles all ChromaDB operations for document collections.

    ARCHITECTURAL GUIDELINES:
    =========================

    ALL ChromaDB CLIENT MANAGEMENT MUST HAPPEN IN THIS CLASS:
    ========================================================

    ALLOWED IN DOCUMENT CLASS:
    - Direct calls to ChromaDB client (create_collection, get_collection, delete_collection, etc.)
    - Low-level collection management and metadata operations
    - Direct manipulation of embeddings, documents, metadatas, and IDs

    WORKFLOW PATTERN:
    ===============
    1. MCP receives command and validates parameters
    2. MCP creates or gets Document instance
    3. MCP calls appropriate Document method
    4. Document method handles all ChromaDB operations
    5. Document returns results to MCP
    6. MCP formats and returns response to user

    EXAMPLE:
    ========
    MCP: document = Document(name, chroma_client)
    MCP: result = document.create_collection_method()
    MCP: return result

    REASONS FOR THIS PATTERN:
    =======================
    - Encapsulation: All vector DB logic in one place
    - Testability: ChromaDB operations isolated from MCP logic
    - Maintainability: Changes to ChromaDB API only affect Document class
    - Consistency: Uniform error handling and validation
    - Abstraction: MCP doesn't need ChromaDB details

    FORMATTING GUIDELINES:

    - __NO EMOJIS__ in code, comments, or user-facing strings
    - Clean, readable output without decorative elements
    - All user messages and logs use clear text only
    """

    @staticmethod
    def check_chromadb_connection(chroma: ClientAPI) -> None:
        """
        Validate ChromaDB client connection by checking heartbeat.

        Args:
            chroma: ChromaDB client instance to validate

        Raises:
            ConnectionError: If ChromaDB is not responding
        """
        try:
            chroma.heartbeat()
            logger.info("ChromaDB connection validated successfully")
        except Exception as e:
            logger.error(f"ChromaDB connection test failed: {str(e)}")
            raise ConnectionError(f"Unable to connect to ChromaDB server: {str(e)}")

    @staticmethod
    def check_document_exists(document_name: str, chroma: ClientAPI) -> bool:
        """
        Check if a document collection exists without creating it.

        Args:
            document_name: Name of the collection to check
            chroma: ChromaDB client instance

        Returns:
            bool: True if collection exists, False if not
        """
        try:
            documents = Document.list_all_documents(chroma)
            collection_names = [c.name for c in documents]
            return document_name in collection_names
        except Exception:
            # If we can't get the list, assume it doesn't exist
            logger.warning(f"Failed to check collection existence for '{document_name}'")
            return False

    @staticmethod
    def create_empty_collection(document_name: str, chroma: ClientAPI) -> str:
        """
        Create a new empty document collection.

        Args:
            document_name: Name for the new collection
            chroma: ChromaDB client instance

        Returns:
            str: Success or error message
        """
        try:
            chroma.create_collection(document_name)
            logger.info(f"Successfully created empty collection '{document_name}'")
            return f"SUCCESS: Created empty collection '{document_name}'"
        except Exception as e:
            logger.error(f"Failed to create collection '{document_name}': {str(e)}")
            return f"ERROR: Failed to create collection '{document_name}': {str(e)}"

    @staticmethod
    def list_all_documents(chroma: ClientAPI) -> List[Collection]:
        """
        List all document collections in the ChromaDB database.

        Args:
            chroma: ChromaDB client instance

        Returns:
            List[Collection]: List of all document collections
        """
        documents = chroma.list_collections()  # ChromaDB uses "collections" internally
        logger.info(f"Found {len(documents)} document collections in database")
        return documents

    def __init__(self,
                 document_name: str,
                 chroma: ClientAPI,
                 embeddings_agent: Embeddings = None,
                 read_only: bool = False):

        self._name = document_name
        self._chroma = chroma
        self._embeddings_agent = embeddings_agent
        self._collection = None
        self._exists = False
        self._read_only = read_only

        # Validate ChromaDB connection first
        Document.check_chromadb_connection(self._chroma)

        # Get it if it exists
        try:
            self._collection = self._chroma.get_collection(document_name)
            logger.info(f"Found existing collection '{document_name}'")
            self._exists = True
        except Exception:
            pass

        if not self._collection:
            raise ValueError(f"Document '{document_name}' not found")
           
    @property
    def document(self) -> str:
        return self._name

    @property
    def collection(self) -> Collection:
        return self._collection

    @property
    def metadata(self) -> dict:
        return self._collection.metadata or {}

    @property
    def exists(self) -> bool:
        return self._exists

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def modified_at(self) -> Optional[str]:
        """Get last modification timestamp."""
        return self.metadata.get("modified_at")

    @property
    def cleaned_at(self) -> Optional[str]:
        """Get last cleanup timestamp."""
        return self.metadata.get("cleaned_at")

    def update_modified_time(self) -> None:
        """
        Update modification timestamp in document metadata.
        """
        self.document_metadata({Const.MODIFIED_AT: get_current_time()})

    def update_cleaned_time(self) -> None:
        """Update cleanup timestamp in document metadata."""
        self.document_metadata({Const.CLEANED_AT: get_current_time()})

    def should_clean(self) -> bool:
        """Check if document needs cleaning based on timestamps."""
        modified_at = self.modified_at
        cleaned_at = self.cleaned_at

        if not modified_at:
            return False  # No modifications recorded

        if not cleaned_at:
            return True  # Never cleaned but has modifications

        # Compare ISO timestamps
        return modified_at > cleaned_at
    
    def document_metadata(self, changes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Modify the collection metadata, can initialize it if needed
        """
        metadata = self._collection.metadata or {}
        if changes:
            metadata.update(changes)
            self._collection.modify(metadata=metadata)

        return metadata

    def new_document_from_file(self, filename: str, max_file_size: int, encoding: str) -> bool:
        """
        Prepare new document for file import by chunking the file and setting up metadata.
        Assumes collection exists - this method only prepares the loaded content.
        """
        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only with existing content. Cannot import new content.")

        logger.info(f"Reading file {filename} and breaking into chunks")
        try:
            file = FileHandler(filename=filename, encoding=encoding, max_file_size=max_file_size)
        except Exception as e:
            logger.exception(f"Caught exception trying to read file: {filename}")
            raise Exception(f"Unable to read file {filename}: {str(e)}")

        splitter = MarkdownTextSplitter(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
        pos = 0
        total_chunks = 0

        # Safety limit to prevent infinite loops
        max_iterations = 10000
        iteration_count = 0

        # Set up metadata for chunked loading
        self.document_metadata({ Const.STATE: Const.LOADING,
                                 Const.FILENAME: file.file_path,
                                 Const.FILE_SIZE: file.size,
                                 Const.ENCODING: encoding,
                                 Const.LAST_ID: None,
                                 Const.FIRST_ID: None
                               })


        while pos <= file.size and iteration_count < max_iterations:
            buffer, read_size = file.read_encoded_chunk(pos, min(file.PROCESS_BUFFER, file.size-pos))
            # No more data to read
            if read_size == 0:
                logger.info("Read zero bytes, all done!")
                break

            # buffer is decoded to str from bytes using the encoding from FileHandler
            chunks = splitter.split_text(buffer)

            # If we're not at the end of the file, keep the last chunk to add to the next batch
            logger.info(f"Split into {len(chunks)} chunks.")
            total_chunks += len(chunks)

            # Send the batches off for processing
            embedding_list = self._embeddings_agent.batch_document(chunks)

            if embedding_list is None:
                logger.error(f"Batch embedding completely failed for {len(chunks)} chunks. Skipping this buffer.")
                raise LookupError(f"Batch embedding completely failed for {len(chunks)} chunks. Skipping this buffer.")

            if len(embedding_list) != len(chunks):
                logger.warning(f"Embedding list length {len(embedding_list)} doesn't match chunks {len(chunks)}. This may cause misalignment.")
            else:
                logger.info(f"Got back {len(embedding_list)} chunks.")


            # Update the chunks in ChromaDB
            for index, embedding in enumerate(embedding_list):
                if embedding is None:
                    logger.error(f"Embedding for chunk {index} is None, skipping this chunk.\n{chunks[index]}")
                    continue
                self.append_chunk(new_chunk_id(), chunks[index], embedding)

            pos += read_size
            iteration_count += 1

        if iteration_count >= max_iterations:
            logger.warning(f"Reached maximum iterations ({max_iterations}) while processing file {filename}")
            raise Exception(f"File processing exceeded maximum iterations limit: {filename}")

        # After all that, mark the collection as ready
        now = get_current_time()
        self.document_metadata({ Const.STATE: Const.READY,
                                 Const.CLEANED_AT: now,
                                 Const.MODIFIED_AT: now })

        logger.info(f"Processed file {filename}: {total_chunks} chunks from {file.size} bytes")

        return True

    def export_document_to_filename(self, filename: str) -> bool:
        """
        Write the document out to a file
        """
        metadata = self.document_metadata()
        curr = metadata.get(Const.FIRST_ID)

        if not curr:
            logger.warning("Document is broken or empty!")
            return False
        
        try:
            encoding = metadata.get(Const.ENCODING, FileHandler.DEFAULT_ENCODINGS[0])
            with open(filename, "w", encoding=encoding) as fp:
                while curr:
                    logger.debug(f"Writing out chunk {curr}")
                    chunk = self.collection.get(ids=[curr], include=["metadatas", "documents"])
                    fp.write(chunk["documents"][0])
                    curr = chunk["metadatas"][0][Const.NEXT_ID]

        except Exception:
            logger.error(f"Caught error trying to write data to '{filename}'")
            raise

        return True

    def search_document(self, query: str) -> List[Dict]:
        """
        Searches the ChromaDB sourcebook collection for relevant chunks with metadata.
        Returns chunks with their IDs and metadata for precise editing.
        """
        logger.info(f"Searching sourcebook for: {query}")

        embedding = self._embeddings_agent.query(query)
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=20,
            include=['documents', 'metadatas']
        )

        if not results['documents'] or not results['ids']:
            logger.warning("Document search returned no results.\nquery: {query}")
            return []

        # Return detailed results for precise chunk identification
        detailed_results = []
        for i in range(len(results['documents'][0])):
            detailed_results.append({
                'chunk_id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else None
            })

        return detailed_results

    def clean_document(self, force: bool = False) -> str:
        """
        Clean orphaned chunks from document.

        Args:
            force: If True, clean regardless of dirty state. If False, only clean if needed.

        Returns:
            Operation result message
        """
        if not self.exists:
            raise ValueError(f"Document '{self._name}' does not exist")

        if self._read_only:
            return "Read-only document, skipping cleanup"

        # Check if cleanup is needed (unless force=True)
        if not force and not self.should_clean():
            return "Document already clean"

        logger.info("Cleaning up dirty chunks after workflow...")
        try:
            all_chunks = self.collection.get(include=['metadatas', 'ids'])
            chunks_to_delete = []

            # Identify chunks that need cleanup
            for index, chunk_id in enumerate(all_chunks['ids']):
                metadata = all_chunks['metadatas'][index] if all_chunks['metadatas'] else {}

                # Track chunks marked as deleted
                if metadata and metadata.get(Const.DIRTY):
                    if metadata.get(Const.PREV_ID) is None and metadata.get(Const.NEXT_ID) is None:
                        chunks_to_delete.append(chunk_id)
                        logger.debug(f"Chunk {chunk_id} marked for deletion")
                    else:
                        msg = f"Chunk {chunk_id} marked for deletion but still attached:\n"
                        msg += f"{metadata[Const.PREV_ID]}\t{metadata[Const.NEXT_ID]}"
                        logger.warning(msg)

            # Delete chunks marked for deletion
            if chunks_to_delete:
                self.collection.delete(ids=chunks_to_delete)
                logger.info(f"Deleted {len(chunks_to_delete)} marked chunks")

            logger.info(f"[SUCCESS] Cleaned up {len(chunks_to_delete)} chunks after workflow")

            # Update cleaned timestamp after any cleaning attempt (even if no chunks found)
            self.document_metadata({ Const.CLEANED_AT: get_current_time() })

            return f"Cleaned up {len(chunks_to_delete)} chunks after workflow completion"

        except Exception:
            logger.error(f"Error during clean_document!")
            raise

    def set_next_id(self, chunk_id: str, next_id: str) -> bool:
        """
        Update the chunk_id's next_id
        """
        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot update metadata.")

        if not chunk_id:
            # No chunk to update (empty chunk_id means no next/prev chunk)
            return True
            
        try:
            self.update_chunk_metadata(chunk_id, { Const.NEXT_ID: next_id })
        except Exception:
            logger.error(f"Failed to update the next id for {chunk_id} to {next_id}.")
            raise

        return True

    def set_prev_id(self, chunk_id: str, prev_id: str) -> bool:
        """
        Update the previous link in the chunk_id's linked list

        chunk_id  - the chunk_id to modify
        prev_id   - the new previous id to set for the chunk_id
        """
        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot update metadata.")

        if not chunk_id:
            # No chunk to update (empty chunk_id means no next/prev chunk)
            return True

        try:
            self.update_chunk_metadata(chunk_id, { Const.PREV_ID: prev_id })
        except Exception:
            logger.error(f"Failed to update the prev id for {chunk_id} to {prev_id}.")
            raise

        return True
    
    def get_chunk_metadata(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the metadata for the chunk specified.
        """
        metadatas = self.collection.get(ids=[chunk_id]).get("metadatas", [])
        return None if metadatas is None or len(metadatas) == 0 else metadatas[0]

    def set_chunk_metadata(self, chunk_id: str, value: Dict[str, Any]) -> bool:
        """
        Set the metadata for the chunk specified, overwrites any existing value.
        """
        try:
            self.collection.update(ids=[chunk_id], metadatas=[value])
        except Exception:
            logger.exception(f"Trying to update metadata for {chunk_id}: {value}")
            return False

        return True

    def update_chunk_metadata(self, chunk_id: str, changes: Dict[str, Any]) -> bool:
        """
        Only change the keys provided, other metadata keys are unmodified.
        """
        metadata = self.get_chunk_metadata(chunk_id=chunk_id)
        if not metadata:
            return False
        metadata.update(changes)
        return self.set_chunk_metadata(chunk_id=chunk_id, value=metadata)
                  
    def append_chunk(self, new_chunk_id: str, content: str, embedding: List[float]) -> bool:
        """
        Add new chunk to the end of the collection
        """
        if not self.collection.metadata:
            raise Exception(f"ERROR: The document {self.document} was not initialized for chunking.")

        metadata = self.document_metadata()
        last_id = metadata.get(Const.LAST_ID)

        try:
            # Filter None values from metadata to avoid ChromaDB rejection
            metadata = {Const.MODIFIED_AT: get_current_time()}
            if last_id is not None:
                metadata[Const.PREV_ID] = last_id
            # Remove NEXT_ID=None to avoid ChromaDB rejection - log if it was causing issues
            # metadata[Const.NEXT_ID] = None  # Not setting to prevent rejection

            # Detailed logging for debugging ChromaDB additions
            logger.debug(f"Appending chunk - ID: {new_chunk_id}")
            logger.debug(f"Appending chunk - Content length: {len(content)} chars")
            logger.debug(f"Appending chunk - Embedding dimension: {len(embedding)}")
            logger.debug(f"Appending chunk - Metadata: {metadata}")
            logger.debug(f"Appending chunk - Last ID: {last_id}")

            self.collection.add(embeddings=[embedding],
                                ids=[new_chunk_id],
                                documents=[content],
                                metadatas=[metadata])

            # If there is a current "last" chunk, set the "next_id" on the current chunk to the new one
            if last_id:
                self.set_next_id(last_id, new_chunk_id)

            # If there's not existing "last" chunk, we're first (and last)!
            else:
                self.document_metadata({ Const.FIRST_ID: new_chunk_id })

            self.document_metadata({ Const.LAST_ID: new_chunk_id })
        except Exception as e:
            return False

        return True

    def delete_chunk(self, target_chunk_id: str) -> str:
        """
        Remove the specified chunk
        """
        if not self.exists:
            raise ValueError(f"Document '{self._name}' does not exist")

        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot delete chunks.")

        logger.info(f"Deleting chunk: {target_chunk_id}")

        # Get the metadata for the chunk to be deleted
        metadata = self.get_chunk_metadata(chunk_id=target_chunk_id)
        document_metadata = self.document_metadata()

        # Update the prev and next chunks
        next_id = metadata.get(Const.NEXT_ID)
        prev_id = metadata.get(Const.PREV_ID)

        try:
            # Last chunk - collection is now empty
            if not next_id and not prev_id:
                logger.warning(f"Deleting last chunk from document {self.name}, document is empty!")
                self.document_metadata({ Const.LAST_ID: None, Const.FIRST_ID: None })
            else:
                # If we have a next id, change the "previous" link in the next chunk to our "previous" link
                if next_id:
                    self.set_prev_id(next_id, prev_id, target_chunk_id)
                # If we don't have a next link, check to see if we're the last chunk and update the last chunk if we are
                elif document_metadata.get(Const.LAST_ID) == target_chunk_id:
                    self.document_metadata({ Const.LAST_ID: prev_id })
                
                # If we have a previous id, change the "next" link in the previous chunk to our "next" link
                if prev_id:
                    self.set_next_id(prev_id, next_id, target_chunk_id)
                elif document_metadata.get(Const.FIRST_ID) == target_chunk_id:
                    self.document_metadata({ Const.FIRST_ID: next_id })

            # Orphan the chunk and mark it dirty
            self.set_chunk_metadata(chunk_id=target_chunk_id,
                                    value={ Const.MODIFIED_AT: get_current_time(),
                                            Const.PREV_ID: None,
                                            Const.NEXT_ID: None,
                                            Const.OLD_PREV_ID: prev_id,
                                            Const.OLD_NEXT_ID: next_id,
                                            Const.DIRTY: True 
                                        })

            # Update modification timestamp when chunk marked dirty
            self.update_modified_time()
        except Exception:
            logger.error(f"Error deleting chunk {target_chunk_id}")
            return f"Error deleting chunk {target_chunk_id}"

        return f"Successfully deleted chunk {target_chunk_id}"

    def delete_document(self) -> str:
        """
        Delete the entire document/collection from ChromaDB.

        Returns:
            str: Operation result message
        """
        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot delete document.")

        logger.info(f"Deleting entire document: '{self._name}'")

        try:
            # Delete the entire collection from ChromaDB
            self._chroma.delete_collection(self._name)
            logger.info(f"Successfully deleted document '{self._name}' and all its contents")

            return f"Successfully deleted document '{self._name}' and all its contents"

        except Exception as e:
            logger.error(f"Failed to delete document '{self._name}': {str(e)}")
            raise ValueError(f"Failed to delete document '{self._name}': {str(e)}")

    def replace_chunk(self, target_chunk_id: str, new_content: str) -> str:
        """
        Replace a specific chunk, computing the vector embedding.

        Args:
            target_chunk_id: ID of the chunk to replace
            new_content: New content for the chunk

        Returns:
            New chunk ID of the replacement
        """
        if not self.exists:
            raise ValueError(f"Document '{self._name}' does not exist")

        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot modify chunks.")

        target_chunk_id = self.assure_target_chunk(target_chunk_id)
        logger.info(f"Replacing chunk {target_chunk_id}")

        new_id = new_chunk_id()

        try:
            # Lookup the old chunk
            metadata = self.get_chunk_metadata(chunk_id=target_chunk_id)
            document_metadata = self.document_metadata()
            embedding = self._embeddings_agent.document(new_content)

            # Ensure required metadata keys exist (defaulting to empty string if not present)
            metadata[Const.MODIFIED_AT] = get_current_time()  # Always update modification time

            self.collection.add(
                embeddings=[embedding],
                ids=[new_id],
                documents=[new_content],
                metadatas=[metadata],
            )
            logger.info(f"Added replacement chunk {new_id} with computed embedding")

        except Exception:
            logger.error(f"Error adding replacement chunk {new_id}")
            raise

        try:
            next_id = metadata.get(Const.NEXT_ID)
            prev_id = metadata.get(Const.PREV_ID)
            # Update the next chunk's previous chunk to the new_id, if it exists
            if next_id:
                self.set_prev_id(next_id, new_id)
            # If we're the end of the linked list, change it to the new id
            elif document_metadata.get(Const.LAST_ID) == target_chunk_id: 
                self.document_metadata({Const.LAST_ID: new_id})

            if prev_id:
                self.set_next_id(prev_id, new_id)
            # If we're the beginning of the linked list, change it to the new id
            elif document_metadata.get(Const.FIRST_ID) == target_chunk_id:
                self.document_metadata({Const.FIRST_ID: new_id})

            # Orphan the chunk and mark it dirty
            self.set_chunk_metadata(chunk_id=target_chunk_id,
                                    value={ Const.MODIFIED_AT: get_current_time(),
                                            Const.PREV_ID: None,
                                            Const.NEXT_ID: None,
                                            Const.OLD_PREV_ID: prev_id,
                                            Const.OLD_NEXT_ID: next_id,
                                            Const.REPLACE_ID: new_id,
                                            Const.DIRTY: True 
                                        })        
        except Exception:
            logger.error(f"Error orphaning old chunk {target_chunk_id}")
            raise

        return f"Successfully replaced chunk with {new_id}"

    def walk_up_list(self, target_chunk_id: str) -> Tuple[int, str]:
        """
        Move up the list looking for a clean link
        """
        distance = 1  # We're already one step away from our target
        check = target_chunk_id
        while check:
            chunk_metadata = self.get_chunk_metadata(chunk_id=check)
            if not chunk_metadata.get(Const.DIRTY):
                scan = distance
                curr = chunk_metadata.get(Const.NEXT_ID)
                while curr and scan > 0:
                    curr = self.get_chunk_metadata(chunk_id=curr).get(Const.NEXT_ID)
                    scan -= 1

                logger.info(f"Tracing up the list, we found {curr}, {scan} chunks away.")
                if not scan and curr:
                    return scan, curr

            check = chunk_metadata.get(Const.PREV_ID) or chunk_metadata.get(Const.OLD_PREV_ID)
            distance += 1

        logger.info(f"Tracing back, we went {distance} chunks without finding a match {check}")
        # If we get here, we failed
        return distance, check        

    def walk_down_list(self, target_chunk_id: str) -> Tuple[int, str]:
        """
        Move down the list looking for a clean link
        """
        distance = 1  # We're already one step away from our target
        check = target_chunk_id
        while check:
            chunk_metadata = self.get_chunk_metadata(chunk_id=check)
            # Found a clean link, follow it the other direction to its corresponding chunk
            if not chunk_metadata.get(Const.DIRTY):
                scan = distance
                curr = chunk_metadata.get(Const.PREV_ID)
                while curr and scan > 0:
                    curr = self.get_chunk_metadata(chunk_id=curr).get(Const.PREV_ID)
                    scan -= 1

                logger.info(f"Tracing down the list, we found {curr}, {scan} chunks away.")
                if not scan and curr:
                    return scan, curr

            check = chunk_metadata.get(Const.NEXT_ID) or chunk_metadata.get(Const.OLD_NEXT_ID)
            distance += 1

        logger.info(f"Tracing down, we went {distance} chunks without finding a match {check}")
        # If we get here, we failed
        return distance, check        

    def assure_target_chunk(self, target_chunk_id: str, direction: Optional[str] = Const.PREV_ID) -> str:
        """
        Check that the target chunk is not dirty, try to find the appropriate clean chunk if it is.
        """
        # Check if the chunk is dirty
        target_metadata = self.get_chunk_metadata(chunk_id=target_chunk_id)
        if not target_metadata.get(Const.DIRTY):
            # We're clean!
            return target_chunk_id
        
        logger.warning(f"Trying to modify a dirty chunk {target_chunk_id} trying to locate alternate.")
        # Should be limited, recurse
        replace_id = target_metadata.get(Const.REPLACE_ID)
        if replace_id:
            logger.info(f"Found replace_id {replace_id}, checking it now.")
            return self.assure_target_chunk(replace_id, direction)

        # Scanning instead
        prev_id = target_metadata.get(Const.OLD_PREV_ID)
        next_id = target_metadata.get(Const.OLD_NEXT_ID)

        # Up, then down
        if direction == Const.PREV_ID:
            distance, found_chunk_id = self.walk_up_list(prev_id)
            if found_chunk_id and distance == 0:
                return found_chunk_id

            distance, found_chunk_id = self.walk_down_list(next_id)
            if found_chunk_id and distance == 0:
                return found_chunk_id
        # Down, then up
        else:
            distance, found_chunk_id = self.walk_down_list(next_id)
            if found_chunk_id and distance == 0:
                return found_chunk_id

            distance, found_chunk_id = self.walk_up_list(prev_id)
            if found_chunk_id and distance == 0:
                return found_chunk_id

        # Not found
        raise ValueError("Unable to locate source target chunk!")


    def add_chunk(self, target_chunk_id: str, new_content: str) -> str:
        """
        Add a new chunk after the target, computing the vector embedding.

        Args:
            target_chunk_id: ID of the chunk to add after
            new_content: Content for the new chunk

        Returns:
            New chunk ID of the inserted chunk
        """
        if not self.exists:
            raise ValueError(f"Document '{self._name}' does not exist")

        if self._read_only:
            raise ValueError(f"Document '{self._name}' is read-only. Cannot add chunks.")

        target_chunk_id = self.assure_target_chunk(target_chunk_id)
        logger.info(f"Adding new chunk after {target_chunk_id}")

        # Lookup the target chunk
        embedding = self._embeddings_agent.document(new_content)

        new_id = new_chunk_id()
        target_metadata = self.get_chunk_metadata(chunk_id=target_chunk_id)
        metadata = { Const.PREV_ID: target_chunk_id,
                     Const.NEXT_ID: target_metadata.get(Const.PREV_ID),
                     Const.MODIFIED_AT: get_current_time()
                   }

        try:
            # Use the provided embedding instead of generating one
            self.collection.add(
                embeddings=[embedding],
                ids=[new_id],
                documents=[new_content],
                metadatas=[metadata],
            )
            logger.info(f"Added new chunk {new_id}")
        except Exception:
            logger.error(f"Error adding new chunk {new_id}")
            raise

        self.set_next_id(target_chunk_id, new_id)
        # If we've added after the last chunk, update the document's last_id
        if not metadata.get(Const.NEXT_ID):
            last_id = self.document_metadata().get(Const.LAST_ID)
            if last_id == target_chunk_id:
                self.document_metadata({ Const.LAST_ID: new_id })

        return f"Successfully inserted chunk {new_id}"


def get_current_time() -> str:
    """
    Return the modified time in standard format
    """
    return datetime.datetime.now(tz=datetime.UTC).isoformat()


def new_chunk_id() -> str:
    """
    Create a new chunk id
    """
    return str(uuid.uuid4())
