#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ./scripts/configure_environment.sh
case "${1:-quick}" in
    quick|full) ;;
    *) echo "usage: ./reproduce.sh [quick|full]" >&2; exit 2 ;;
esac
uv sync --frozen
py="$UV_PROJECT_ENVIRONMENT/bin/python"
if [ "${1:-quick}" = full ]; then
    "$py" -m insurance_eval.download_inputs --embeddings
    "$py" -m insurance_eval.encode_questions
else
    "$py" -m insurance_eval.download_inputs
fi
"$py" -m insurance_eval.create_dataset_splits
"$py" -m insurance_eval.train_intent_classifiers tfidf
if [ "${1:-quick}" = full ]; then "$py" -m insurance_eval.train_intent_classifiers embedding; fi
"$py" -m unittest discover -s tests -v
