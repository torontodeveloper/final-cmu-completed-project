import os
from dotenv import load_dotenv
from openai import OpenAI
from incontext_learning import incontext_prompt, candidate_cv
import json
import random
from sklearn.metrics import f1_score,confusion_matrix,classification_report


load_dotenv()

client = OpenAI()

MODEL = "gpt-6.2-astra"


SAMPLE = 10  # validation jobs to score, keeps cost and time low

with open("train_data.json") as f:
    train = json.load(f)
    print(f"Train data {len(train)}")
with open("test_data.json") as f:
    test = json.load(f)
    print(f"Test data {len(test)}")


random.seed(42)
relevant = [j for j in train if j["label"] == "RELEVANT"]
print("Relevant:", len(relevant))
not_relevant = [j for j in train if j["label"] == "NOT_RELEVANT"]
print("Not relevant:", len(not_relevant))
shots = random.sample(relevant, 4) + random.sample(not_relevant, 3)
random.shuffle(shots)


def describe(job):
    return f"Job title: {job['title']}\nLocation: {job['location']}"


def build_prompt(job, use_shots):
    parts = [
        "You are an expert technical recruiter evaluating job fit.",
        f"CANDIDATE CV:\n{candidate_cv}",
        """
        Evaluate the job using these criteria:

        1. Technical Skills:
           Does the candidate have the required technical skills?

        2. Experience:
           Does the candidate's professional experience match the role?

        3. Seniority:
           Is the role appropriate for the candidate's experience level?

        4. Responsibilities:
           Are the job responsibilities aligned with the candidate's background?

        A job is RELEVANT when there is a strong overall match.
        Do not require an exact match of every skill.

        Answer with exactly one label:
        RELEVANT or NOT_RELEVANT.
        """,
    ]

    if use_shots:
        for s in shots:
            parts.append(f"{describe(s)}\nLabel: {s['label']}")

    parts.append(f"{describe(job)}\nLabel:")

    return "\n\n".join(parts)


def build_prompt_chain_of_thought(job, use_shots):
    parts = [
        "You are an expert technical recruiter.",
        f"CANDIDATE CV:\n{candidate_cv}",
        """
        Evaluate whether this job matches the candidate.

        Consider:
        1. Technical skills and qualifications.
        2. Professional experience.
        3. Seniority and role responsibilities.

        Think through the evidence before making your decision.
        Do not assume a job is relevant just because its title
        sounds similar to the candidate's experience.

        Return exactly one label:
        RELEVANT or NOT_RELEVANT.
        """,
    ]

    if use_shots:
        for s in shots:
            parts.append(f"{describe(s)}\nLabel: {s['label']}")

    parts.append(f"{describe(job)}\nLabel:")
    return "\n\n".join(parts)


def classify(job, use_shots):
    response = client.responses.create(
        model=MODEL, input=build_prompt(job, use_shots)
    )
    answer = response.output_text.strip().upper()
    return "NOT_RELEVANT" if answer.startswith("NOT") else "RELEVANT"

def classify_with_cot(job, use_shots):
    response = client.responses.create(
        model=MODEL, input=build_prompt_chain_of_thought(job, use_shots)
    )
    answer = response.output_text.strip().upper()
    print("cot ANSWER",answer)
    return "NOT_RELEVANT" if answer.startswith("NOT") else "RELEVANT"



eval_set = test
for use_shots in (True,):
    print("Training jobs:", len(train))

    # correct = sum(classify_with_cot(j, use_shots) == j["label"] for j in eval_set)
    # name = "few-shot" if use_shots else "zero-shot"
    # print(f"{name}: {correct}/{len(eval_set)} = {correct / len(eval_set):.3f}")
    y_true = [job["label"] for job in eval_set]
    y_predict = [classify_with_cot(job,True) for job in eval_set]
    f1score = f1_score(y_true,y_predict,pos_label='RELEVANT')
    classificationReport = classification_report(y_true,y_predict)
    confusionMatrix = confusion_matrix(y_true,y_predict,labels=['NOT_RELEVANT','RELEVANT'])
print(f'F1 score {f1score}')
print(f'Classifiation Report =======>{classificationReport}')
print(f'Confusion Matrix ========>{confusionMatrix}')
print(train[0].keys())
print(json.dumps(train[0], indent=2)[:4000])
