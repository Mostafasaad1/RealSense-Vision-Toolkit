import os
import re

# --- CONFIG ---
PROJECT_ROOT = "/home/ubuntu/Projects/Research/scripts/project-root/Finished_projects/RealSense-Vision-Toolkit"

README_FILE = os.path.join(PROJECT_ROOT, "file2.md")
print(README_FILE)
# Detect file headers like: ### path/to/file.py
FILE_HEADER_RE = re.compile(r"^###\s+(.+)$")
# Capture any fenced code block (```python ... ```, ```yaml ... ```, or ``` ... ```)
CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


def extract_code_blocks(readme_path):
    """Parse README and return mapping {filepath: code_content}"""
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    lines = content.splitlines()
    results = {}
    current_file = None
    buffer = []

    for line in lines:
        # Detect file header
        match = FILE_HEADER_RE.match(line.strip())
        if match:
            if current_file and buffer:
                block = "\n".join(buffer)
                code_match = CODE_BLOCK_RE.search(block)
                if code_match:
                    results[current_file] = code_match.group(1).strip()
            current_file = match.group(1).strip()
            buffer = []
        else:
            buffer.append(line)

    # Handle last block
    if current_file and buffer:
        block = "\n".join(buffer)
        code_match = CODE_BLOCK_RE.search(block)
        if code_match:
            results[current_file] = code_match.group(1).strip()

    return results


def write_files(snippets, root_dir):
    """Write extracted snippets into correct paths under root_dir"""
    for rel_path, code in snippets.items():
        target_path = os.path.join(root_dir, rel_path)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        print(f"[OK] Wrote {rel_path}")


if __name__ == "__main__":
    if not os.path.exists(README_FILE):
        raise FileNotFoundError(f"README.md not found at {README_FILE}")

    snippets = extract_code_blocks(README_FILE)
    write_files(snippets, PROJECT_ROOT)

    print("\n✅ Extraction complete!")
