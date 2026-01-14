# lunwen-read

一个面向 AI PM 的论文阅读智能体示例，基于 **LangChain**（热门且稳定的开源智能体框架）实现。该智能体可以自动摘要论文、输出产品经理视角的简报，并支持交互问答。

## 功能亮点
- 自动提炼论文摘要：问题、方法、实验、结论、局限一目了然。
- 生成 AI PM 简报：从产品痛点到落地建议，快速转化为产品洞察。
- 交互问答：针对论文内容提问，快速得到基于摘要的回答。

## 目录结构
- `paper_reader_agent.py`：主程序，构建 LangChain 智能体并提供 CLI。
- `requirements.txt`：依赖列表。

## 安装
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用方式
设置环境变量（以 OpenAI 为例）：
```bash
export OPENAI_API_KEY="你的key"
export OPENAI_MODEL="gpt-4o-mini"  # 可选
```

生成 PM 简报：
```bash
python paper_reader_agent.py path/to/paper.pdf
```

输出论文摘要：
```bash
python paper_reader_agent.py path/to/paper.pdf --mode summary
```

直接提问：
```bash
python paper_reader_agent.py path/to/paper.pdf --question "这篇论文的核心创新是什么？"
```

交互模式：
```bash
python paper_reader_agent.py path/to/paper.pdf --mode interactive
```

## 设计说明
- **LangChain Agent**：通过 `create_openai_functions_agent` 构建工具型智能体。
- **工具集合**：摘要、PM 简报、关键洞察、问答四类工具。
- **面向 AI PM**：输出聚焦产品痛点、价值、指标、落地建议与风险。
