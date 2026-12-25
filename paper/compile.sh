#!/bin/bash
# compile.sh - Compile ACL 2027 RSI paper
# Usage: ./compile.sh [options]
# Options:
#   --clean    Remove auxiliary files before compiling
#   --distclean Remove all generated files
#   --watch    Watch for changes and auto-compile

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
MAIN="main"
BUILD_DIR="build"
LATEX="pdflatex"
BIBTEX="bibtex"

# Parse arguments
CLEAN=false
DISTCLEAN=false
WATCH=false

for arg in "$@"; do
    case $arg in
        --clean)
            CLEAN=true
            ;;
        --distclean)
            DISTCLEAN=true
            ;;
        --watch)
            WATCH=true
            ;;
        *)
            echo -e "${RED}Unknown option: $arg${NC}"
            echo "Usage: $0 [--clean] [--distclean] [--watch]"
            exit 1
            ;;
    esac
done

# Clean function
clean_files() {
    echo -e "${YELLOW}Cleaning auxiliary files...${NC}"
    rm -f ${BUILD_DIR}/*.aux ${BUILD_DIR}/*.log ${BUILD_DIR}/*.out \
          ${BUILD_DIR}/*.bbl ${BUILD_DIR}/*.blg ${BUILD_DIR}/*.toc \
          ${BUILD_DIR}/*.lof ${BUILD_DIR}/*.lot ${BUILD_DIR}/*.fls \
          ${BUILD_DIR}/*.fdb_latexmk ${BUILD_DIR}/*.synctex.gz
}

# Distclean function
distclean_files() {
    echo -e "${YELLOW}Removing all generated files...${NC}"
    clean_files
    rm -f ${BUILD_DIR}/${MAIN}.pdf
    rm -rf ${BUILD_DIR}
}

# Compile function
compile_paper() {
    echo -e "${GREEN}Compiling ${MAIN}.tex...${NC}"
    
    # Create build directory if it doesn't exist
    mkdir -p ${BUILD_DIR}
    
    # First pass
    echo "  [1/5] First pass..."
    ${LATEX} -interaction=nonstopmode -output-directory=${BUILD_DIR} ${MAIN} > /dev/null 2>&1 || {
        echo -e "${RED}Error: First LaTeX pass failed${NC}"
        exit 1
    }
    
    # BibTeX
    echo "  [2/5] Running BibTeX..."
    ${BIBTEX} ${BUILD_DIR}/${MAIN} > /dev/null 2>&1 || {
        echo -e "${YELLOW}Warning: BibTeX had warnings (check ${BUILD_DIR}/${MAIN}.blg)${NC}"
    }
    
    # Second pass
    echo "  [3/5] Second pass..."
    ${LATEX} -interaction=nonstopmode -output-directory=${BUILD_DIR} ${MAIN} > /dev/null 2>&1 || {
        echo -e "${RED}Error: Second LaTeX pass failed${NC}"
        exit 1
    }
    
    # Third pass (resolve references)
    echo "  [4/5] Third pass..."
    ${LATEX} -interaction=nonstopmode -output-directory=${BUILD_DIR} ${MAIN} > /dev/null 2>&1 || {
        echo -e "${RED}Error: Third LaTeX pass failed${NC}"
        exit 1
    }
    
    # Fourth pass (pagewise lineno offsets converge after page numbers settle)
    echo "  [5/5] Fourth pass (pagewise line numbers)..."
    ${LATEX} -interaction=nonstopmode -output-directory=${BUILD_DIR} ${MAIN} > /dev/null 2>&1 || {
        echo -e "${RED}Error: Fourth LaTeX pass failed${NC}"
        exit 1
    }
    
    # Check if PDF was created
    if [ -f ${BUILD_DIR}/${MAIN}.pdf ]; then
        echo -e "${GREEN}✓ Compilation successful!${NC}"
        echo -e "${GREEN}  PDF: ${BUILD_DIR}/${MAIN}.pdf${NC}"
        echo -e "${GREEN}  Size: $(du -h ${BUILD_DIR}/${MAIN}.pdf | cut -f1)${NC}"
    else
        echo -e "${RED}✗ Compilation failed: PDF not found${NC}"
        exit 1
    fi
}

# Watch function
watch_changes() {
    echo -e "${GREEN}Watching for changes...${NC}"
    echo "Press Ctrl+C to stop"
    
    # Use fswatch if available, otherwise use inotifywait or find
    if command -v fswatch &> /dev/null; then
        fswatch -o *.tex sections/*.tex references.bib | while read f; do
            echo -e "\n${YELLOW}Change detected, recompiling...${NC}"
            compile_paper
        done
    elif command -v inotifywait &> /dev/null; then
        inotifywait -m -e modify *.tex sections/*.tex references.bib | while read; do
            echo -e "\n${YELLOW}Change detected, recompiling...${NC}"
            compile_paper
        done
    else
        echo -e "${RED}Error: No file watcher found (fswatch or inotifywait)${NC}"
        echo "Install with: brew install fswatch (macOS) or apt-get install inotify-tools (Linux)"
        exit 1
    fi
}

# Main execution
if [ "$DISTCLEAN" = true ]; then
    distclean_files
    exit 0
fi

if [ "$CLEAN" = true ]; then
    clean_files
fi

if [ "$WATCH" = true ]; then
    watch_changes
else
    compile_paper
fi