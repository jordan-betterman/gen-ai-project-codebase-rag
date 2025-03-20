from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from langchain_huggingface import HuggingFacePipeline
from langchain_openai import ChatOpenAI
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from lora_code_writer_flow.tools.custom_tool import CodeRetriever


@CrewBase
class BaseCodeCrew:
    """Code Crew"""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def code_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["coding_rag_researcher"],
            function_calling_llm=ChatOpenAI(model="gpt-3.5-turbo"),
            tools=[CodeRetriever()],
        )

    @agent
    def code_writer(self) -> Agent:
        model_path = "models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/57aa3c6599c53705406c648e7acca7e11dc45ea3"
        model = AutoModelForCausalLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        llm_pipeline = HuggingFacePipeline(pipeline=pipe)
        return Agent(
            config=self.agents_config["code_writer"],
            llm=None,
            function_calling_llm=None,
            function=lambda input: llm_pipeline.invoke(input),
        )

    @task
    def research_code(self) -> Task:
        return Task(
            config=self.tasks_config["research_code"],
        )

    @task
    def write_code(self) -> Task:
        return Task(config=self.tasks_config["write_code"])

    @crew
    def crew(self) -> Crew:
        """Creates the Research Crew"""
        return Crew(
            agents=self.agents,  # Automatically created by the @agent decorator
            tasks=self.tasks,  # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
        )
