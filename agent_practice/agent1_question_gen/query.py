import os
import json
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.flow.flow import Flow, listen, start, router, or_

load_dotenv()

# --- 1. LLMs (Fast JSON for planning, Thinking enabled for heavy engineering content) ---
fast_llm = LLM(
    model="ollama_chat/qwen3:4b",
    base_url="http://localhost:11434",
    temperature=0.2,
    timeout=600,
    max_tokens=8192,    
    extra_body={"think": False, "options": {"num_ctx": 16384}}
)

reasoning_llm = LLM(
    model="ollama_chat/qwen3:4b",
    base_url="http://localhost:11434",
    temperature=0.6,
    timeout=600,
    max_tokens=16384,
    extra_body={"think": True, "options": {"num_ctx": 32768}}
)

# --- 2. Schemas ---
class PlannedTopic(BaseModel):
    question_number: int
    title: str
    difficulty: str = Field(description="Beginner, Intermediate, Advanced, or Production Level")
    topic_category: str
    core_concepts: List[str]

class TopicBatch(BaseModel):
    topics: List[PlannedTopic]

class SessionRequest(BaseModel):
    total_plan_size: int = Field(default=100, description="Total curriculum size requested (e.g. 100)")
    generate_now_count: int = Field(default=1, description="How many questions to generate in this run (default 1)")
    xyz_topics: str = Field(description="The core subject/topics requested by the user")

class CareerBuilderState(BaseModel):
    user_query: str = ""
    output_dir: str = "./crewai_100_practice"
    xyz_topics: str = "CrewAI Agentic Systems"
    total_plan_size: int = 100
    generate_now_count: int = 1
    generated_this_run: int = 0
    curriculum: List[PlannedTopic] = []

# --- 3. Dedicated Agents ---
task_planner = Agent(
    role="Curriculum Task Planner",
    goal="Parse user prompt to extract target topics (XYZ), total curriculum size, and how many items to generate right now.",
    backstory="You translate user study requests into structured execution parameters.",
    llm=fast_llm,
    verbose=False
)

topic_planner = Agent(
    role="CrewAI Topic Architect",
    goal="Design a structured, progressive syllabus of engineering topics covering the requested XYZ domains.",
    backstory="You build industry-grade AI engineering roadmaps scaling from foundational concepts to production deployments.",
    llm=fast_llm,
    verbose=True
)

question_creator = Agent(
    role="Agentic AI Problem Designer",
    goal="Write realistic, unambiguous engineering problem statements with exact JSON schemas, constraints, and test cases.",
    backstory="You create rigorous system design specifications following Format 1 strictly without leaking solutions.",
    llm=reasoning_llm,
    verbose=True
)

hint_generator = Agent(
    role="Agentic AI Mentor",
    goal="Create progressive 7-level pedagogical hints and partial code skeletons based on a given problem statement.",
    backstory="You guide engineers step-by-step from problem decomposition to partial code skeletons following Format 2 strictly.",
    llm=reasoning_llm,
    verbose=True
)

answer_generator = Agent(
    role="Principal Agentic AI Solutions Architect",
    goal="Produce comprehensive solution evaluations featuring 3 architectural approaches, diagrams, and performance benchmarks.",
    backstory="You write production-ready CrewAI reference architectures, failure analyses, and comparison tables following Format 3 strictly.",
    llm=reasoning_llm,
    verbose=True
)

# --- 4. Flow Orchestration ---
# --- 4. Flow Orchestration ---
class ThreeAgentCareerFlow(Flow[CareerBuilderState]):

    def _plan_file(self):
        return os.path.join(self.state.output_dir, "curriculum_plan.json")

    @start()
    def setup_and_plan_topics(self):
        os.makedirs(self.state.output_dir, exist_ok=True)
        for sub in ["question", "hint", "answer"]:
            os.makedirs(os.path.join(self.state.output_dir, sub), exist_ok=True)

        # 1. Extract dynamic intent
        intent_task = Task(
            description=(
                f"Analyze this user query: '{self.state.user_query}'.\n"
                "Extract: (1) xyz_topics they want to master, (2) total_plan_size (default 100), "
                "and (3) generate_now_count (if they ask to generate all 100 or a specific batch like 'next 5', extract that number; otherwise default to 1)."
            ),
            expected_output="SessionRequest JSON.",
            agent=task_planner,
            output_pydantic=SessionRequest
        )
        intent: SessionRequest = Crew(agents=[task_planner], tasks=[intent_task]).kickoff().pydantic
        self.state.xyz_topics = intent.xyz_topics
        self.state.total_plan_size = intent.total_plan_size

        if self.state.generate_now_count == 1 and intent.generate_now_count > 1:
            self.state.generate_now_count = intent.generate_now_count

        # 2. Load existing 100-topic plan if already generated on disk
        if os.path.exists(self._plan_file()):
            with open(self._plan_file(), "r", encoding="utf-8") as f:
                loaded = [PlannedTopic(**item) for item in json.load(f)]
            # Guarantee sequential 1..N numbering even if LLM duplicated numbers
            for idx, item in enumerate(loaded, start=1):
                item.question_number = idx
            self.state.curriculum = loaded
            print(f"📂 Loaded {len(self.state.curriculum)} planned topics from disk.")
            return

        # 3. Otherwise, generate the 100 topics on XYZ in 4 safe batches of 25
        print(f"🧠 Planning {self.state.total_plan_size} topics on: {self.state.xyz_topics}...")
        batches = [
            ("Beginner", 1, 25),
            ("Intermediate", 26, 50),
            ("Advanced", 51, 75),
            ("Production Level", 76, 100),
        ]
        all_topics: List[PlannedTopic] = []

        for diff, start_idx, end_idx in batches:
            if start_idx > self.state.total_plan_size:
                break
            actual_end = min(end_idx, self.state.total_plan_size)
            count = actual_end - start_idx + 1

            plan_task = Task(
                description=(
                    f"Create {count} distinct '{diff}' CrewAI engineering topics numbered {start_idx} to {actual_end}.\n"
                    f"Focus areas (XYZ topics): {self.state.xyz_topics}.\n"
                    f"Avoid repeating these already planned titles: {[t.title for t in all_topics[-15:]]}"
                ),
                expected_output=f"TopicBatch JSON containing {count} topics.",
                agent=topic_planner,
                output_pydantic=TopicBatch
            )
            batch_res: TopicBatch = Crew(agents=[topic_planner], tasks=[plan_task]).kickoff().pydantic
            all_topics.extend(batch_res.topics)

        # Enforce clean 1..N numbering
        for idx, item in enumerate(all_topics, start=1):
            item.question_number = idx

        self.state.curriculum = all_topics
        with open(self._plan_file(), "w", encoding="utf-8") as f:
            json.dump([t.model_dump() for t in all_topics], f, indent=2)
        print(f"✅ Saved {len(all_topics)} planned topics to {self._plan_file()}")

    def _get_next_unsolved_topic(self) -> Optional[PlannedTopic]:
        """Finds the first topic in curriculum_plan.json that doesn't have all 3 files saved yet."""
        for topic in self.state.curriculum:
            q_tag = f"Q{topic.question_number:03d}"
            q_exists = os.path.exists(os.path.join(self.state.output_dir, "question", f"{q_tag}.md"))
            h_exists = os.path.exists(os.path.join(self.state.output_dir, "hint", f"{q_tag}.md"))
            a_exists = os.path.exists(os.path.join(self.state.output_dir, "answer", f"{q_tag}.md"))
            if not (q_exists and h_exists and a_exists):
                return topic
        return None

    @listen(or_("setup_and_plan_topics", "next_item"))
    def generate_one_triplet(self):
        topic = self._get_next_unsolved_topic()
        if not topic:
            return

        q_num = topic.question_number
        q_tag = f"Q{q_num:03d}"
        print(f"\n🚀 [{self.state.generated_this_run + 1}/{self.state.generate_now_count}] Building {q_tag}: {topic.title}")

        with open("format1.txt", "r", encoding="utf-8") as f:
            format1_template = f.read()
        with open("format2.txt", "r", encoding="utf-8") as f:
            format2_template = f.read()
        with open("format3.txt", "r", encoding="utf-8") as f:
            format3_template = f.read()

        # Agent 1: question_creator
        t_question = Task(
            description=(
                f"Create Question #{q_num}: {topic.title} ({topic.difficulty}).\n"
                f"Category: {topic.topic_category} | Concepts: {topic.core_concepts}.\n"
                f"Strictly follow Format 1:\n{format1_template}"
            ),
            expected_output="Complete Question markdown following Format 1.",
            agent=question_creator
        )

        # Agent 2: hint_generator
        t_hint = Task(
            description=(
                f"Create the 7-level progressive Hint for Question #{q_num} based on the problem specification.\n"
                f"Strictly follow Format 2:\n{format2_template}"
            ),
            expected_output="Complete Hint markdown following Format 2.",
            agent=hint_generator,
            context=[t_question]
        )

        # Agent 3: answer_generator
        t_answer = Task(
            description=(
                f"Create the complete Solution Evaluation (Approaches 1, 2, 3, diagrams, metrics table) for Question #{q_num}.\n"
                f"Strictly follow Format 3:\n{format3_template}"
            ),
            expected_output="Complete Solution Evaluation markdown following Format 3.",
            agent=answer_generator,
            context=[t_question, t_hint]
        )

        triplet_crew = Crew(
            agents=[question_creator, hint_generator, answer_generator],
            tasks=[t_question, t_hint, t_answer],
            process=Process.sequential
        )
        triplet_crew.kickoff()

        # --- ADDED: Save each agent's output to disk ---
        with open(os.path.join(self.state.output_dir, "question", f"{q_tag}.md"), "w", encoding="utf-8") as f:
            f.write(f"{t_question.output.raw}\n\n---\n👉 [View Hint](../hint/{q_tag}.md) | [View Answer](../answer/{q_tag}.md)\n")

        with open(os.path.join(self.state.output_dir, "hint", f"{q_tag}.md"), "w", encoding="utf-8") as f:
            f.write(f"{t_hint.output.raw}\n\n---\n⬅️ [Back to Question](../question/{q_tag}.md) | 👉 [View Answer](../answer/{q_tag}.md)\n")

        with open(os.path.join(self.state.output_dir, "answer", f"{q_tag}.md"), "w", encoding="utf-8") as f:
            f.write(f"{t_answer.output.raw}\n\n---\n⬅️ [Back to Question](../question/{q_tag}.md) | [Back to Hint](../hint/{q_tag}.md)\n")

        self.state.generated_this_run += 1
        print(f"💾 Saved {q_tag} across question/, hint/, and answer/.")

    # --- ADDED: Dynamic loop router ---
    @router(generate_one_triplet)
    def loop_controller(self):
        if self._get_next_unsolved_topic() is None:
            return "complete"
        if self.state.generated_this_run < self.state.generate_now_count:
            return "next_item"
        return "complete"

    # --- ADDED: Final summary step ---
    @listen("complete")
    def wrap_up(self):
        remaining = sum(
            1 for t in self.state.curriculum
            if not os.path.exists(os.path.join(self.state.output_dir, "answer", f"Q{t.question_number:03d}.md"))
        )
        print(f"\n🏁 Run finished! Generated {self.state.generated_this_run} triplet(s). Remaining in plan: {remaining}/{len(self.state.curriculum)}.")


# Run the Flow
flow = ThreeAgentCareerFlow()
flow.kickoff(inputs={
    "user_query": "Generate all remaining questions",
    "generate_now_count": 100
})