#!/bin/env bash

INPUT_FOLDER="/home/marceau/PycharmProjects/churroless_churro_ter/pdftests"
OUTPUT_FOLDER="/home/marceau/PycharmProjects/churroless_churro_ter/pdftests_out"
PAGES_START=1
PAGES_END="" # If set to empty, it will process all pages
NB_CORES=8

commands=()

docs=$(find "$INPUT_FOLDER" -name "*.pdf")
docs=$(echo "$docs" | sed 's/^\.\///g')
printf "%s\n" "$docs"
while read -r DOC_PATH; do
    echo "$DOC_PATH"
    base_name=$(basename ${DOC_PATH})
    base_stem=$(basename ${DOC_PATH} .pdf)
    slug=$(echo "$base_stem" | cut -c1-10)
    output_dir="$OUTPUT_FOLDER/${base_stem%.pdf}"
    mkdir -p "$output_dir"
    if [ -z "$PAGES_END" ]; then
        commands+=("pdftoppm -forcenum -q -f $PAGES_START -r 300 -jpeg \"$DOC_PATH\" \"$output_dir/${slug}\"")
    else
        commands+=("pdftoppm -forcenum -q -f $PAGES_START -l $PAGES_END -r 300 -jpeg \"$DOC_PATH\" \"$output_dir/${slug}\"")
    fi
done <<< "$docs"

type -a parallel >/dev/null 2>&1 || echo 'parallel is not installed you can install it with:\n(wget -O - pi.dk/3 || curl pi.dk/3/ || fetch -o - http://pi.dk/3) | bash'; exit 0

echo "Commands to be executed:"
printf "%s\n"  "${commands[@]}" | parallel --bar -P $NB_CORES

# (wget -O - pi.dk/3 || curl pi.dk/3/ || fetch -o - http://pi.dk/3) | bash