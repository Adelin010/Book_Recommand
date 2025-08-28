#! /bin/bash

export OPENAI_API_KEY=""

if [ "$1" == "-a" ]; then 

    [ ! -d "venv/" ] && python3 -m venv "venv"
    source "venv/bin/activate"
    [ -f "req.txt" ] && pip install -r "req.txt"
    return

elif [ "$1" == "-d" ]; then
    deactivate
    return
fi 