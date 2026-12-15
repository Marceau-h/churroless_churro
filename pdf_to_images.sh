#!/bin/env bash

INPUT_FOLDER="/path/to/input/folder"
OUTPUT_FOLDER="/path/to/output/folder"
PAGES_START=1
PAGES_END="" # If set to empty, it will process all pages

docs=$(find "$INPUT_FOLDER" -name "*.pdf")
docs=$(echo "$docs" | sed 's/^\.\///g')
printf "%s\n" "$docs"
while read -r DOC_NAME; do
    echo "$DOC_NAME"
    slug=$(echo "$DOC_NAME" | cut -c1-10)
    mkdir -p "$OUTPUT_FOLDER/${DOC_NAME%.pdf}"
    if [ -z "$PAGES_END" ]; then
        pdftoppm -f $PAGES_START -r 300 -png "$DOC_NAME" "$OUTPUT_FOLDER/${DOC_NAME%.pdf}/${slug}"
    else
        pdftoppm -f $PAGES_START -l $PAGES_END -r 300 -png "$DOC_NAME" "$OUTPUT_FOLDER/${DOC_NAME%.pdf}/${slug}"
    fi
done <<< "$docs"
