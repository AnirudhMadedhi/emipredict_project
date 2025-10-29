#!/bin/bash
python data/generate_synthetic_dataset.py --out data/emi_demo.csv --nrows 5000 --seed 123
streamlit run streamlit_app.py
