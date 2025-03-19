import os

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv
from langchain_huggingface import HuggingFacePipeline
from langchain_openai import ChatOpenAI
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from lora_code_writer_flow.tools.custom_tool import CodeRetriever

load_dotenv()


def my_step_callback(agent, task, llm_used):
    """Logs agent and LLM information after each task."""
    print(f"Agent: {agent.name} used LLM: {llm_used.model}")


@CrewBase
class LoraCodeCrew:
    """Code Crew"""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def code_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["coding_rag_researcher"],
            tools=[CodeRetriever()],
            llm=None,
        )

    @agent
    def code_writer(self) -> Agent:
        base_model_name = "models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/57aa3c6599c53705406c648e7acca7e11dc45ea3"
        lora_model_name = "models/lora_model/model"

        config = PeftConfig.from_pretrained(lora_model_name)
        model = AutoModelForCausalLM.from_pretrained(base_model_name)
        model = PeftModel.from_pretrained(model, lora_model_name)
        model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        llm_pipeline = HuggingFacePipeline(pipeline=pipe)

        return Agent(
            config=self.agents_config["code_writer"],
            llm=None,
            function=lambda input: llm_pipeline.invoke(input),
            # step_callback=my_step_callback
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
