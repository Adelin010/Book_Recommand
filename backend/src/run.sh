#! /bin/bash

file=""

if [ -z "$1" ]; then
    read -p "Name of main file to be executed: " file
    [ "$file" == "" ] && file="main.py"
fi 

streamlit run "$file" 