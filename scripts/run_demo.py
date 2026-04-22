#!/usr/bin/env python3
"""Script to run the privacy-preserving ML demo."""

import subprocess
import sys
import os
from pathlib import Path


def main():
    """Run the Streamlit demo."""
    # Get the project root directory
    project_root = Path(__file__).parent.parent
    
    # Change to project root
    os.chdir(project_root)
    
    # Check if Streamlit is installed
    try:
        import streamlit
        print("✅ Streamlit is installed")
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit"], check=True)
    
    # Check if demo file exists
    demo_path = project_root / "demo" / "app.py"
    if not demo_path.exists():
        print(f"❌ Demo file not found: {demo_path}")
        return 1
    
    print("🚀 Starting Privacy-Preserving ML Demo...")
    print("📱 Open your browser to: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the demo")
    print("-" * 50)
    
    try:
        # Run Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(demo_path),
            "--server.port", "8501",
            "--server.address", "localhost"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running demo: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
