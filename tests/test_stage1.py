"""
Stage 1 Verification Script: Environment, Project Structure, and Dependencies
"""
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

def test_environment_and_structure():
    print("=" * 60)
    print("STAGE 1 VERIFICATION REPORT")
    print("=" * 60)
    
    # 1. Python Version Check
    print(f"[1] Python Version: {sys.version.split()[0]}")
    assert sys.version_info >= (3, 9), "Python 3.9+ is required for modern GenAI and FAISS packages."
    print("    -> Python version check PASSED.")

    # 2. Project Directory Structure Check
    base_dir = Path(__file__).resolve().parent.parent
    expected_dirs = ["src", "tests", "data"]
    for d in expected_dirs:
        dir_path = base_dir / d
        assert dir_path.is_dir(), f"Expected directory {d} missing at {dir_path}"
        print(f"    -> Directory confirmed: {d}/")
    print("[2] Directory Structure Check PASSED.")

    # 3. Critical Files Check
    expected_files = ["requirements.txt", ".gitignore", ".env.example", "src/__init__.py"]
    for f in expected_files:
        file_path = base_dir / f
        assert file_path.is_file(), f"Expected file {f} missing at {file_path}"
        print(f"    -> File confirmed: {f}")
    print("[3] Critical Files Check PASSED.")

    # 4. Git Security & Secrets Protection Check
    gitignore_path = base_dir / ".gitignore"
    with open(gitignore_path, "r", encoding="utf-8") as gf:
        content = gf.read()
    assert ".env" in content, "CRITICAL ERROR: .env is not listed in .gitignore!"
    print("[4] Git Security Check PASSED (.env is shielded from version control).")

    # 5. Environment Variables Loading Check
    # Test safe loading with python-dotenv
    env_file = base_dir / ".env"
    if not env_file.exists():
        print("[5] Notice: .env does not exist yet. Testing dotenv safe fallback...")
    load_dotenv(dotenv_path=env_file)
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        masked_key = gemini_key[:4] + "..." + gemini_key[-4:] if len(gemini_key) > 8 else "***"
        print(f"    -> GEMINI_API_KEY detected: {masked_key}")
    else:
        print("    -> No GEMINI_API_KEY set yet (Expected for fresh setup).")
    print("[5] Environment Loading Check PASSED.")

    # 6. Library Imports Check
    print("\n[6] Checking Library Installations:")
    packages = [
        ("PyMuPDF (fitz)", "fitz"),
        ("Sentence-Transformers", "sentence_transformers"),
        ("FAISS", "faiss"),
        ("Google GenAI SDK", "google.genai"),
        ("Streamlit", "streamlit"),
        ("Python Dotenv", "dotenv")
    ]
    
    all_installed = True
    for display_name, module_name in packages:
        try:
            mod = __import__(module_name)
            ver = getattr(mod, "__version__", "Available")
            print(f"    -> {display_name:<25}: INSTALLED (v{ver})")
        except ImportError as e:
            print(f"    -> {display_name:<25}: NOT INSTALLED ({e})")
            all_installed = False

    print("=" * 60)
    if all_installed:
        print("RESULT: STAGE 1 VERIFICATION SUCCESSFUL - All packages and checks passed!")
    else:
        print("RESULT: Dependencies are still installing or need installation.")
    print("=" * 60)
    return all_installed

if __name__ == "__main__":
    success = test_environment_and_structure()
    sys.exit(0 if success else 1)
