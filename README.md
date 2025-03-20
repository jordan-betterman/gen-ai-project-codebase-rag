[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/QnV1lZz2)

# Codebase RAG

The goal of this RAG application is to see how a RAG could help with traversing a large codebase. The idea is to create a RAG application that helps with writing new code with the styling, formatting, and consistent libraries that the codebase has used before as well as provide information of existing functions that do the task the user asks the LLM to create. The following is order of improvements was added to the RAG application to try and improve its overall performance.

**Sample outputs are providied in [compare_prompts.ipynb](src/compare_prompts.ipynb)**

# Setup

## Download Data & Models

```bash
make download_data
make download_lora_model
make download_base_model
```

## Embed Text

```bash
make embed_text
```

# Run Streamlit UI

```bash
make run_streamlit
```

# Response Comparison discussion

The biggest difference between using the RAG and basic LLMs compared to the LORA response is that it writes the whole function instead of just writing the docstring. The other difference is that the LORA code uses the same packages that the codebase uses. This is extremely helpful for the use case as it maintains the same packages that have been previously used by other functions. So, overall the LORA model does well and 
