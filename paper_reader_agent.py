import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()


@dataclass
class PaperContext:
    title: str
    full_text: str
    summary: str
    pm_brief: str
    highlights: List[str]


def read_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf_text(path)
    return read_text_file(path)


def chunk_text(text: str, chunk_size: int = 1800, chunk_overlap: int = 200) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)


def build_summary(llm: ChatOpenAI, text: str) -> str:
    chunks = chunk_text(text)
    map_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是论文阅读助手，请用中文提炼每段要点，强调研究问题、方法、实验和结论。",
            ),
            ("human", "论文内容:\n{chunk}\n\n输出精炼要点："),
        ]
    )
    reduce_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是论文阅读助手，请基于要点生成完整摘要，结构包含：问题、方法、实验、结论、局限。",
            ),
            ("human", "要点列表:\n{summaries}\n\n输出结构化摘要："),
        ]
    )

    chunk_summaries = []
    for chunk in chunks:
        response = llm.invoke(map_prompt.format_messages(chunk=chunk))
        chunk_summaries.append(response.content)

    combined = "\n".join(chunk_summaries)
    response = llm.invoke(reduce_prompt.format_messages(summaries=combined))
    return response.content


def build_pm_brief(llm: ChatOpenAI, summary: str) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一名AI产品经理，请将论文摘要转化为面向AI PM的简报。",
            ),
            (
                "human",
                """论文摘要:\n{summary}\n\n请输出以下结构的PM简报：
1. 解决的用户/业务痛点
2. 核心创新点与产品价值
3. 关键指标或实验结果
4. 适用场景与落地建议
5. 风险、限制与需要验证的假设
6. 下一步实验或迭代方向""",
            ),
        ]
    )
    response = llm.invoke(prompt.format_messages(summary=summary))
    return response.content


def extract_highlights(llm: ChatOpenAI, summary: str) -> List[str]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "请从摘要中提取最重要的5条洞察，每条一句话。",
            ),
            ("human", "摘要:\n{summary}\n\n输出要点列表："),
        ]
    )
    response = llm.invoke(prompt.format_messages(summary=summary))
    lines = [line.strip("- ") for line in response.content.splitlines() if line.strip()]
    return lines[:5]


def build_context(llm: ChatOpenAI, paper_path: Path) -> PaperContext:
    text = extract_text(paper_path)
    summary = build_summary(llm, text)
    pm_brief = build_pm_brief(llm, summary)
    highlights = extract_highlights(llm, summary)
    return PaperContext(
        title=paper_path.stem,
        full_text=text,
        summary=summary,
        pm_brief=pm_brief,
        highlights=highlights,
    )


def create_agent(llm: ChatOpenAI, context: PaperContext) -> AgentExecutor:
    @tool
    def get_summary() -> str:
        """返回论文摘要。"""
        return context.summary

    @tool
    def get_pm_brief() -> str:
        """返回AI PM简报。"""
        return context.pm_brief

    @tool
    def get_highlights() -> List[str]:
        """返回关键洞察列表。"""
        return context.highlights

    @tool
    def answer_question(question: str) -> str:
        """基于论文内容回答问题。"""
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是论文助手，请基于论文内容回答问题。如果无法确定，请说明原因。",
                ),
                (
                    "human",
                    "论文摘要:\n{summary}\n\n问题: {question}\n\n回答：",
                ),
            ]
        )
        response = llm.invoke(
            qa_prompt.format_messages(summary=context.summary, question=question)
        )
        return response.content

    tools = [get_summary, get_pm_brief, get_highlights, answer_question]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是AI PM论文阅读智能体，重点帮助产品经理理解论文并转化为产品洞察。",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=False)


def run_interactive(agent: AgentExecutor) -> None:
    print("已进入交互模式，输入问题或需求，输入 exit 退出。")
    while True:
        question = input("你：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        result = agent.invoke({"input": question, "chat_history": []})
        print(f"\n助手：{result['output']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI PM论文阅读智能体")
    parser.add_argument("paper", type=str, help="论文PDF或文本路径")
    parser.add_argument("--question", type=str, help="直接提问")
    parser.add_argument("--mode", choices=["brief", "summary", "interactive"], default="brief")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("请先设置 OPENAI_API_KEY 环境变量")

    llm = ChatOpenAI(model=args.model, temperature=0)
    context = build_context(llm, Path(args.paper))
    agent = create_agent(llm, context)

    if args.question:
        result = agent.invoke({"input": args.question, "chat_history": []})
        print(result["output"])
        return

    if args.mode == "summary":
        print(context.summary)
    elif args.mode == "brief":
        print(context.pm_brief)
    else:
        run_interactive(agent)


if __name__ == "__main__":
    main()
