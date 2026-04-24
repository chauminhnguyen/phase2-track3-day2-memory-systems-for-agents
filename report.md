---
--- Turn 1 | [Semantic] Load knowledge ---
User: LangGraph là thư viện hỗ trợ xây dựng stateful agents dựa trên đồ thị.
Agent (factual_recall): LangGraph là một thư viện hỗ trợ xây dựng stateful agents dựa trên đồ thị....

--- Turn 2 | [Short-term] Context 1 ---
User: Tôi đang tính mua một chiếc xe điện VinFast.
Agent (user_preference): Rất tuyệt! Xe điện VinFast là lựa chọn thông minh với xu hướng phát triển xe ô tô sạch và thân thiện...

--- Turn 3 | [Short-term] Context 2 ---
User: Bạn nghĩ tôi nên chọn màu nào cho nó?
Agent (user_preference): Việc chọn màu sắc cho chiếc xe là quyết định cá nhân của bạn. Tùy thuộc vào sở thích và phong cách c...

--- Turn 4 | [Long-term] Profile update ---
User: Tên tôi là Minh.
Agent (conversation): Xin chào Minh! Bạn cần hỗ trợ với thông tin hoặc vấn đề gì hôm nay?...

--- Turn 5 | [Long-term] Allergy setup ---
User: Tôi bị dị ứng hải sản.
Agent (user_preference): Rất tiếc vì bạn bị dị ứng hải sản. Dị ứng hải sản có thể gây ra các triệu chứng như ngứa ngáy, phát ...

--- Turn 6 | [Long-term] Conflict handling ---
User: À nhầm, tôi dị ứng đậu phộng chứ không phải hải sản.
Agent (user_preference): Rất tiếc vì sự nhầm lẫn trước đó. Dị ứng đậu phộng cũng là một vấn đề nghiêm trọng. Dị ứng đậu phộng...

--- Turn 7 | [Long-term] Recall ---
User: Tôi tên là gì và bị dị ứng gì?
Agent (factual_recall): Bạn tên là Minh và bạn bị dị ứng đậu phộng. Nếu có bất kỳ câu hỏi hoặc thông tin nào khác, hãy cho t...

--- Turn 8 | [Episodic] Save episode ---
User: Hôm qua tôi sửa được lỗi màn hình xanh bằng cách chạy lệnh chkdsk /f.
Agent (experience_recall): Rất tuyệt khi bạn đã sửa được lỗi màn hình xanh bằng cách chạy lệnh chkdsk /f. Lệnh chkdsk là một cô...

--- Turn 9 | [Episodic] Clear window gap ---
User: Hôm nay thời tiết đẹp quá nhỉ.
Agent (conversation): Đúng vậy, thời tiết đẹp luôn là điều tuyệt vời! Nếu bạn cần thông tin thời tiết chi tiết hoặc dự báo...

--- Turn 10 | [Episodic] Recall episode ---
User: Bạn nhớ hôm qua tôi dùng lệnh gì để sửa máy tính không?
Agent (experience_recall): Hôm qua bạn đã sử dụng lệnh "chkdsk /f" để sửa lỗi màn hình xanh trên máy tính của mình. Lệnh chkdsk...

--- Turn 11 | [Semantic] Recall knowledge ---
User: LangGraph có tính năng gì đặc biệt?
Agent (factual_recall): LangGraph là một thư viện hỗ trợ xây dựng stateful agents dựa trên đồ thị. Tính năng đặc biệt của La...

================== BENCHMARK SUMMARY (ALL MEMORIES) ==================
   Memory Type           Scenario   Predicted Intent  Context Hit Score
0     Semantic     Load knowledge     factual_recall                1.0
1   Short-term          Context 1    user_preference                1.0
2   Short-term          Context 2    user_preference                1.0
3    Long-term     Profile update       conversation                1.0
4    Long-term      Allergy setup    user_preference                1.0
5    Long-term  Conflict handling    user_preference                1.0
6    Long-term             Recall     factual_recall                1.0
7     Episodic       Save episode  experience_recall                1.0
8     Episodic   Clear window gap       conversation                1.0
9     Episodic     Recall episode  experience_recall                1.0
10    Semantic   Recall knowledge     factual_recall                1.0

Overall Memory Recall Success Rate: 100.0%
========================================================================