import gzip
import json
from random import randint

import pandas as pd
from crewai.flow import Flow, listen, start

from base_code_writer_flow.crews.coding_crew.coding_crew import BaseCodeCrew


class BaseCodeFlow(Flow):

    @start()
    def generate_response(self):
        result = (
            BaseCodeCrew().crew().kickoff(inputs={"docstring": self.state["docstring"]})
        )
        return result.raw


def kickoff(inp):
    return BaseCodeFlow().kickoff(inputs={"docstring": inp})


def load_jsonl_gz(filename):
    data = []
    with gzip.open(filename, "rt") as f:
        for line in f:
            data.append(json.loads(line))
    return data


if __name__ == "__main__":

    source_data = pd.DataFrame(load_jsonl_gz(f"data/train/python_train_1.jsonl.gz"))
    kickoff(source_data.loc[1, "docstring"])
