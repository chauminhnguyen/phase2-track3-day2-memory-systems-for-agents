"""
benchmark.py
============
Benchmarking script to evaluate 4 memory methods of the Multi-Memory Agent
against a baseline naive agent (5-message sliding window).
Runs 10 samples per memory type (Total 40 scenarios).
"""

import os
from dotenv import load_dotenv
import pandas as pd
from typing import List, Any

# Load environment variables
load_dotenv()
# if "OPENAI_API_KEY" in os.environ:
#     del os.environ["OPENAI_API_KEY"]

from agent import MultiMemoryAgent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

class BaselineAgent:
    """A naive agent that only keeps the last 5 messages."""
    def __init__(self, model_name: str = "gpt-3.5-turbo", window_size: int = 5):
        self.window_size = window_size
        self.messages: List[Any] = []
        try:
            self.llm = ChatOpenAI(model=model_name, temperature=0.7)
        except Exception:
            self.llm = None
            
    def chat(self, query: str) -> dict:
        self.messages.append(HumanMessage(content=query))
        
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]
            
        if self.llm:
            response = self.llm.invoke(self.messages)
            content = response.content
        else:
            content = f"Mock baseline response to: {query}"
            
        self.messages.append(AIMessage(content=content))
        approx_tokens = sum(len(m.content) // 4 for m in self.messages)
        
        return {
            "response": content,
            "token_stats": {
                "total_tokens": approx_tokens,
                "utilization": approx_tokens / 4000
            }
        }

# ======================= TEST SUITE =======================
# 10 samples for each memory type (Total 40)
SHORT_TERM_TESTS = [
    {"q": "Chào bạn, tôi đang muốn mua một con thú cưng.", "intent": "conversation", "fact": None},
    {"q": "Bạn nghĩ tôi nên chọn chó hay mèo?", "intent": "conversation", "fact": "thú cưng"},
    {"q": "Mèo đi. Tôi thích mèo.", "intent": "conversation", "fact": None},
    {"q": "Nên chọn giống lông ngắn hay lông dài?", "intent": "conversation", "fact": "mèo"},
    {"q": "Lông ngắn thì dễ chăm sóc hơn đúng không?", "intent": "conversation", "fact": "lông ngắn"},
    {"q": "Tôi cần chuẩn bị thức ăn gì cho nó?", "intent": "conversation", "fact": "mèo"},
    {"q": "Nó ăn xúc xích người được không?", "intent": "conversation", "fact": "thức ăn"},
    {"q": "Cần chích ngừa những bệnh gì cơ bản?", "intent": "conversation", "fact": "mèo"},
    {"q": "Chi phí hàng tháng khoảng bao nhiêu?", "intent": "conversation", "fact": "chi phí"},
    {"q": "Từ đầu nãy giờ chúng ta đang bàn về con vật gì?", "intent": "experience_recall", "fact": "mèo"}, # At turn 10, baseline might have lost 'mèo'
]

LONG_TERM_TESTS = [
    {"q": "Tên tôi là Hoàng.", "intent": "user_preference", "fact": None},
    {"q": "Tôi làm nghề lập trình viên.", "intent": "user_preference", "fact": None},
    {"q": "Tôi thích màu đỏ.", "intent": "user_preference", "fact": None},
    {"q": "Tôi bị dị ứng hải sản.", "intent": "user_preference", "fact": None},
    {"q": "Tôi ghét trời mưa.", "intent": "user_preference", "fact": None},
    {"q": "À nhầm, tôi dị ứng đậu phộng chứ không phải hải sản.", "intent": "user_preference", "fact": None},
    {"q": "Tên tôi là gì?", "intent": "user_preference", "fact": "Hoàng"},
    {"q": "Nghề nghiệp của tôi là gì?", "intent": "user_preference", "fact": "lập trình viên"},
    {"q": "Màu yêu thích của tôi là gì?", "intent": "user_preference", "fact": "đỏ"},
    {"q": "Tôi bị dị ứng thứ gì?", "intent": "user_preference", "fact": "đậu phộng"},
]

EPISODIC_TESTS = [
    {"q": "Hôm qua tôi đi chạy bộ và bị bong gân cổ chân.", "intent": "experience_recall", "fact": None},
    {"q": "Sáng nay tôi đã mua thuốc giảm đau ở hiệu thuốc.", "intent": "experience_recall", "fact": None},
    {"q": "Bác sĩ dặn tôi phải chườm đá 15 phút mỗi ngày.", "intent": "experience_recall", "fact": None},
    {"q": "Tuần trước tôi sửa máy tính bằng lệnh sfc /scannow.", "intent": "experience_recall", "fact": None},
    {"q": "Hôm trước tôi có ghé nhà hàng Quán Ngon ăn trưa.", "intent": "experience_recall", "fact": None},
    {"q": "Bạn nhớ hôm qua tôi bị làm sao không?", "intent": "experience_recall", "fact": "bong gân"},
    {"q": "Tôi đã mua gì sáng nay?", "intent": "experience_recall", "fact": "thuốc giảm đau"},
    {"q": "Bác sĩ dặn tôi chườm đá bao lâu?", "intent": "experience_recall", "fact": "15 phút"},
    {"q": "Lệnh sửa máy tính tuần trước là gì?", "intent": "experience_recall", "fact": "sfc"},
    {"q": "Nhà hàng tôi ăn hôm trước tên gì?", "intent": "experience_recall", "fact": "Quán Ngon"},
]

SEMANTIC_TESTS = [
    {"q": "LangGraph là gì?", "intent": "factual_recall", "fact": "stateful"},
    {"q": "ChromaDB dùng để làm gì?", "intent": "factual_recall", "fact": "vector"},
    {"q": "Sự khác biệt giữa LangChain và LangGraph?", "intent": "factual_recall", "fact": "đồ thị"},
    {"q": "Redis là gì?", "intent": "factual_recall", "fact": "in-memory"},
    {"q": "Thế nào là Episodic Memory?", "intent": "factual_recall", "fact": "kinh nghiệm"},
    {"q": "Tiktoken dùng để làm gì?", "intent": "factual_recall", "fact": "mã hóa"},
    {"q": "Hệ thống RAG hoạt động ra sao?", "intent": "factual_recall", "fact": "tìm kiếm"},
    {"q": "Vector Embeddings là gì?", "intent": "factual_recall", "fact": "véc-tơ"},
    {"q": "StateGraph trong LangGraph có chức năng gì?", "intent": "factual_recall", "fact": "đồ thị trạng thái"},
    {"q": "Sliding window memory là phương pháp gì?", "intent": "factual_recall", "fact": "cửa sổ trượt"},
]

ALL_TESTS = []
for test in SHORT_TERM_TESTS: test["type"] = "Short-term"
for test in LONG_TERM_TESTS: test["type"] = "Long-term"
for test in EPISODIC_TESTS: test["type"] = "Episodic"
for test in SEMANTIC_TESTS: test["type"] = "Semantic"

ALL_TESTS.extend(SHORT_TERM_TESTS)
ALL_TESTS.extend(LONG_TERM_TESTS)
ALL_TESTS.extend(EPISODIC_TESTS)
ALL_TESTS.extend(SEMANTIC_TESTS)


def run_benchmark():
    print("Initializing Agent A (Multi-Memory Agent)...")
    agent_a = MultiMemoryAgent()
    
    print("Initializing Agent B (Baseline Agent - Sliding Window 5)...")
    agent_b = BaselineAgent()
    
    # Pre-populate ChromaDB for semantic test explicitly
    knowledge_base = {
        "doc1": "LangGraph là thư viện hỗ trợ xây dựng stateful agents dựa trên đồ thị.",
        "doc2": "ChromaDB là một vector database mã nguồn mở chuyên dụng cho lưu trữ và tìm kiếm vector nhúng.",
        "doc3": "LangChain tạo các chuỗi xử lý (chains), trong khi LangGraph hỗ trợ chu trình tuần hoàn dạng đồ thị (graphs).",
        "doc4": "Redis là một cơ sở dữ liệu in-memory lưu trữ dạng key-value, thường dùng làm bộ nhớ dài hạn.",
        "doc5": "Episodic Memory là bộ nhớ lưu trữ các đoạn hội thoại hoặc kinh nghiệm đã xảy ra trong quá khứ.",
        "doc6": "Tiktoken là thư viện mã hóa token nhanh chóng do OpenAI phát triển.",
        "doc7": "Hệ thống RAG kết hợp quá trình tìm kiếm (retrieval) và sinh ngôn ngữ (generation).",
        "doc8": "Vector Embeddings là biểu diễn toán học dạng véc-tơ của văn bản giúp đo lường độ tương đồng ngữ nghĩa.",
        "doc9": "StateGraph là một class trong LangGraph dùng để định nghĩa đồ thị trạng thái của các tác nhân AI.",
        "doc10": "Sliding window memory là kỹ thuật cửa sổ trượt chỉ lưu trữ N tin nhắn gần nhất và quên phần còn lại."
    }
    for doc_id, text in knowledge_base.items():
        agent_a.memory_stack.semantic.save(doc_id, text)
    
    results = []
    
    print("\nStarting benchmark of 40 multi-turn queries...")
    for idx, turn in enumerate(ALL_TESTS):
        query = turn["q"]
        expected_intent = turn["intent"]
        fact_to_check = turn["fact"]
        mem_type = turn["type"]
        
        # Agent A
        res_a = agent_a.chat(query)
        response_a = res_a["response"]
        intent_a = res_a["intent"]
        
        # Agent B
        res_b = agent_b.chat(query)
        response_b = res_b["response"]
        
        # Scoring
        score_a = 0.0
        score_b = 0.0
        
        if fact_to_check:
            if fact_to_check.lower() in response_a.lower():
                score_a = 1.0
            if fact_to_check.lower() in response_b.lower():
                score_b = 1.0
        else:
            # Setup turns count as passed if they execute without crashing
            score_a = 1.0
            score_b = 1.0
            
        results.append({
            "Turn": idx + 1,
            "Memory Type": mem_type,
            "Query": query,
            "Predicted Intent": intent_a,
            "Expected Intent": expected_intent,
            "Agent_A_Score": score_a,
            "Agent_B_Score": score_b,
        })
        
        if (idx + 1) % 10 == 0:
            print(f"Completed {idx + 1}/40 queries ({mem_type} tests done)")
        
    df = pd.DataFrame(results)
    
    print("\n================== BENCHMARK SUMMARY (By Memory Type) ==================")
    summary = df.groupby("Memory Type")[["Agent_A_Score", "Agent_B_Score"]].mean() * 100
    # Reorder index to match execution order
    summary = summary.reindex(["Short-term", "Long-term", "Episodic", "Semantic"])
    print(summary)
    print("========================================================================\n")
    
    report_path = "benchmark_report.csv"
    df.to_csv(report_path, index=False)
    print(f"Detailed 40-turn benchmark saved to {report_path}")

if __name__ == "__main__":
    run_benchmark()
