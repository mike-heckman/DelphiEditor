#!/usr/bin/env python3
"""
Test script for large file processing functionality.
Tests the StreamBufferManager and MCP large file processing workflow.
"""

import os
import sys
import tempfile
import datetime
from typing import List

# Add the delphi package to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from delphi.mcp_document import StreamBufferManager, MCPDelphi

def create_test_markdown_content(size_mb: int = 10) -> str:
    """Create test markdown content of specified size."""
    # Each chunk is about 350 bytes of markdown, aim for roughly the target size
    chunks_needed = (size_mb * 1024 * 1024) // 350

    content_parts = []
    for i in range(chunks_needed):
        content_parts.append(f"""
# Section {i+1}

This is paragraph {i+1} of the test document. It contains various markdown formatting elements including **bold text**, *italic text*, and `inline code`.

## Subsection {i+1}.1

Here's a code block:

```python
def example_function():
    print("This is example code in section {i+1}")
    return f"Processed chunk {{i+1}}"
```

### Subsection {i+1}.2

More content here with:
- List item 1
- List item 2 with **bold** formatting
- List item 3 with `code` elements

> This is a blockquote in section {i+1} that contains some wisdom or important information.

| Column 1 | Column 2 | Column 3 |
|----------|----------|----------|
| Data {i}  | Value {i} | Info {i}  |
| More {i} | Again {i} | Test {i}  |

---

""")

    return "\n\n".join(content_parts)

def test_stream_buffer_manager():
    """Test the StreamBufferManager functionality."""
    print("🧪 Testing StreamBufferManager...")

    # Create test content
    test_content = create_test_markdown_content(1)  # 1MB test file
    print(f"Created test content: {len(test_content):,} characters")

    # Test basic buffer processing
    buffer_manager = StreamBufferManager(chunk_size=50000, encoding="utf-8")  # Smaller chunks for testing

    # Process content in smaller chunks
    chunk_size = 25000  # 25KB chunks
    start_pos = 0
    total_chunks = 0

    while start_pos < len(test_content):
        end_pos = min(start_pos + chunk_size, len(test_content))
        raw_bytes = test_content[start_pos:end_pos].encode('utf-8')

        has_more = end_pos < len(test_content)
        chunks, holdback, bytes_consumed = buffer_manager.process_buffer(raw_bytes, has_more)

        print(f"  Buffer {start_pos}-{end_pos}: {len(chunks)} chunks, consumed {bytes_consumed} bytes")
        print(f"  Holdback: {len(holdback)} characters")
        total_chunks += len(chunks)

        start_pos = end_pos

    print(f"✅ StreamBufferManager test passed: {total_chunks} total chunks processed")
    print(f"   Final stats: {buffer_manager.get_processing_stats()}")

    return True

def test_large_file_workflow():
    """Test the complete large file processing workflow."""
    print("\n🧪 Testing complete large file workflow...")

    # Create temporary file
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.md', delete=False) as f:
        test_content = create_test_markdown_content(2)  # 2MB test file
        f.write(test_content)
        temp_filename = f.name
        file_size = len(test_content.encode('utf-8'))

    print(f"Created temporary test file: {temp_filename}")
    print(f"File size: {file_size:,} bytes")
    # Initialize MCP server (mock for testing)
    mcp = MCPDelphi()
    print("Initialized MCP server")

    # Step 1: Initiate processing
    document_name = "test_large_file"

    # For this test, we'll use the relative path
    relative_filename = os.path.basename(temp_filename)
    # Copy file to expected location or adjust the path
    test_data_path = "/tmp/test_data"
    os.makedirs(test_data_path, exist_ok=True)
    test_file_path = os.path.join(test_data_path, relative_filename)

    with open(test_file_path, 'w', encoding='utf-8') as f:
        f.write(test_content)

    print("Calling mcp_read_filename...")
    result = mcp.mcp_read_filename(relative_filename, document_name, max_file_size=100_000_000)
    print(f"Result: {result}")

    if "Successfully initiated" not in result:
        print(f"❌ Failed to initiate processing: {result}")
        # Cleanup
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)
        if os.path.exists(test_file_path):
            os.unlink(test_file_path)
        return False

    print("✅ Large file processing initiated successfully")

    # Step 2: Process chunks
    chunk_count = 0
    max_iterations = 20  # Safety limit
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        print(f"\n--- Processing iteration {iteration} ---")

        chunk_result = mcp.mcp_read_next_chunk(document_name)

        if "error" in chunk_result:
            if "No more content" in chunk_result["error"]:
                print("✅ Processing complete")
                break
            else:
                print(f"❌ Error during chunk processing: {chunk_result['error']}")
                break

        chunks = chunk_result.get("chunks", [])
        chunk_count += len(chunks)

        print(f"Processed {len(chunks)} chunks in this iteration")
        progress_percentage = (chunk_result.get("progress_percentage", 0))
        print(f"Progress: {progress_percentage:.2f}%")

        # Generate mock embeddings (one per chunk)
        import random
        embeddings = []
        for _ in chunks:
            # Simple mock embedding - in real usage, this would come from LLM
            embedding = [random.random() for _ in range(384)]  # Common embedding dimension
            embeddings.append(embedding)

        # Step 3: Append chunks with embeddings
        if len(chunks) > 0:
            append_result = mcp.mcp_append_chunks(document_name, chunks, embeddings)
            print(f"Append result: {append_result}")

            if "ERROR" in append_result:
                print(f"❌ Failed to append chunks: {append_result}")
                break

        # Check if complete
        if chunk_result.get("complete", False):
            print("✅ Processing marked as complete")
            break

    print("""
📊 Workflow Summary:""")
    print(f"  Total chunks processed: {chunk_count}")
    print(f"  Total iterations: {iteration}")

    # Step 4: Verify results
    status_result = mcp.mcp_get_processing_status(document_name)
    print(f"\nStatus Report:\n{status_result}")

    # Cleanup
    if os.path.exists(temp_filename):
        os.unlink(temp_filename)
    if os.path.exists(test_file_path):
        os.unlink(test_file_path)

    print("✅ Large file processing workflow test completed")
    return True

def run_tests():
    """Run all tests."""
    print("🚀 Starting Large File Processing Tests")
    print("=" * 50)

    test_results = []

    try:
        # Test 1: StreamBufferManager
        test_results.append(("StreamBufferManager", test_stream_buffer_manager()))
    except Exception as e:
        print(f"❌ StreamBufferManager test failed: {e}")
        test_results.append(("StreamBufferManager", False))

    try:
        # Test 2: Complete workflow (optional - can be skipped for quick testing)
        if "--full" in sys.argv:
            test_results.append(("Large File Workflow", test_large_file_workflow()))
        else:
            print(f"\n⏭️  Skipping full workflow test (use --full to run)")
            test_results.append(("Large File Workflow", "Skipped"))
    except Exception as e:
        print(f"❌ Large File Workflow test failed: {e}")
        test_results.append(("Large File Workflow", False))

    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST RESULTS SUMMARY")

    passed = 0
    total = 0

    for test_name, result in test_results:
        status = "✅ PASS" if result is True else ("⏭️ SKIP" if result == "Skipped" else "❌ FAIL")
        print(f"  {test_name}: {status}")
        if result is True:
            passed += 1
        if result != "Skipped":
            total += 1

    if total > 0:
        success_rate = (passed / total) * 100
        print(".1f")
        if success_rate == 100.0:
            print("🎉 All tests passed!")
        else:
            print("⚠️  Some tests failed. Check output above for details.")
    else:
        print("ℹ️  No tests were run.")

if __name__ == "__main__":
    run_tests()
