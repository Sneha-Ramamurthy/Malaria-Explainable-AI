# Reviewer dashboard
From the project folder:

    pip install -r requirements.txt
    streamlit run ui/app.py

It reads only `outputs/`. To rebuild those from `dataset/`, run `python run_all.py`.

Run the command from the project folder, so `.streamlit/config.toml` is picked up. The fonts
(Bricolage Grotesque and Atkinson Hyperlegible Next, SIL Open Font License) are in `ui/static/`
and the page styles are in `ui/style.css`.
