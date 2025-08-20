# AI Resume Assistant

---
## Problem
Job seekers often apply to hundreds of roles, hoping they are the 
perfect match for the position. However, their resumes are 
**not tailored** to each job description, resulting in
qualified candidates being overlooked due to missing key
skills or misaligned language in their resume.
---
## Goal 
**The AI Resume Assistant** helps users:
- **Analyze** how closely their resume aligns with a job posting.
- **Identify** missing keywords or skills recruiters may expect to see.
- **Visualize** keyword overlaps and gaps between resume and description.
- **Receive suggestions**(via OpenAI API) on how to improve wording to make them a better fit.


---

## Tech Stack

| Tool | Purpose |
|------|---------|
| `Python` | Core logic and data handling |
| `PyPDF2` | Extracts text from PDF resumes and job postings |
| `TF-IDF + Cosine Similarity` | Measures alignment between resume and job |
| `Seaborn + Matplotlib` | Creates heatmaps, bar plots, and word clouds |
| `Streamlit` | Builds interactive web UI |
| `OpenAI GPT API` | Suggests bullet point improvements |

---
## Features

- **PDF Upload** – Input your resume and job description.
- **Similarity Score** – See how well your resume matches the job.
- **Top Missing Keywords** – Discover important job posting terms you missed.
- **Keyword Heatmap** – Visualize top TF-IDF differences.
- **Word Clouds** – Compare key language used in both documents.
- **Bullet Point Suggestions** – Automatically improve resume bullet points using an LLM.

---
## Example Workflow

- Upload your resume and the job posting.
- View Similarity Score between the two documents.
- Check Missing Keywords critical for the role.
- Explore Visualizations (heatmaps, bar plots, word clouds).
- Generate Suggestions — AI improves your resume bullet points.

---
## License
This project is licensed under the MIT License.