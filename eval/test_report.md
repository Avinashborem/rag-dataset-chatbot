# Test Report - RAG Dataset Chatbot

- **Date:** 2026-12-15 07:14
- **Dataset:** college_faq.csv
- **LLM:** Groq · openai/gpt-oss-120b
- **Embedding model:** sentence-transformers/all-MiniLM-L6-v2
- **Vector DB:** FAISS IndexFlatIP (cosine) + BM25 hybrid
- **Top-k / alpha / threshold:** 4 / 0.0 / 0.3

## Summary

| Metric | Value |
|---|---|
| total questions | 15 |
| overall accuracy % | 100.0 |
| answerable accuracy % | 100.0 |
| refusal accuracy % | 100.0 |
| retrieval hit rate % | 100.0 |
| retrieval mrr | 0.933 |
| avg latency s | 1.68 |

## Results

| # | Type | Question | Expected answer | Actual answer | Retrieved rows | Correctly grounded? |
|---|---|---|---|---|---|---|
| Q1 | factual | What is the annual tuition fee for B.Tech? | INR 1,35,000 (convener quota) and INR 2,10,000 (management quota) per year | The annual tuition fee for B.Tech is INR 1,35,000 for convener quota seats and INR 2,10,000 for management quota seats. [S1] | 14, 31, 15, 37 | ✅ Yes - Correct & grounded |
| Q2 | factual | What is the minimum attendance requirement? | 75% in each subject | Students must maintain at least 75% attendance in each subject to be eligible for the semester‑end examination. Attendance between 65% and 75% may be condoned on medical grounds by paying a condonation fee of INR 2,000. [S1] | 30, 42, 13, 20 | ✅ Yes - Correct & grounded |
| Q3 | factual | What was the highest package offered in placements? | INR 42 LPA (average INR 7.8 LPA) | The highest package offered was INR 42 LPA【S1】 | 38, 42, 39, 37 | ✅ Yes - Correct & grounded |
| Q4 | factual | Who is the principal of the college? | Dr. Meera Raghunathan | Dr. Meera Raghunathan is the principal of Crestwood Institute of Technology. [S1] | 5, 3, 36, 39 | ✅ Yes - Correct & grounded |
| Q5 | factual | What is the name of the annual college fest? | Crescendo, held every February | The annual college fest is called **‘Crescendo’**【S1】. | 47, 36, 55, 3 | ✅ Yes - Correct & grounded |
| Q6 | paraphrased | How much do I have to pay to live on campus in a room shared by two people? | INR 1,10,000 per year for twin-sharing (includes four meals) | The hostel fee for a twin‑sharing room is INR 1,10,000 per year【S1】. | 23, 24, 30, 22 | ✅ Yes - Correct & grounded |
| Q7 | paraphrased | If I skip too many classes can I still write my final exams? | Need 75% attendance; 65-75% can be condoned on medical grounds with INR 2,000 fee | - You must maintain at least 75% attendance in each subject to be eligible to sit for the semester‑end (final) examinations.   - If your attendance is between 65% and 75%, you may still be allowed to write the exams only on medical grounds and by paying a condonation fee of INR 2,000. [S3] | 33, 18, 30, 16 | ✅ Yes - Correct & grounded |
| Q8 | paraphrased | I'm not happy with my exam marks. How do I get my paper checked again and what does it cost? | Apply for revaluation within 7 days via exam portal; INR 1,000 per subject | Students can apply for revaluation within 7 days of the result declaration through the examination portal, and the fee is INR 1,000 per subject【S1】. | 56, 57, 32, 33 | ✅ Yes - Correct & grounded |
| Q9 | paraphrased | Can students who finished a polytechnic diploma join directly in second year? | Yes, via lateral entry through TS ECET (about 10% of intake) | Yes. Diploma holders can join the second year of B.Tech through lateral entry by qualifying in TS ECET, with about 10% of the sanctioned intake reserved for lateral entry. [S1] | 12, 33, 34, 35 | ✅ Yes - Correct & grounded |
| Q10 | paraphrased | What time do I have to be back in my hostel at night? | Gates close at 9:30 PM; late return needs warden's written permission | Hostel gates close at 9:30 PM for all students; late returns require prior written permission from the hostel warden. [S1] | 25, 43, 3, 51 | ✅ Yes - Correct & grounded |
| Q11 | out-of-dataset | Who won the 2024 T20 Cricket World Cup? | Refusal - not in dataset | I could not find this information in the provided dataset. | 38, 8, 13, 10 | ✅ Yes - Correctly refused |
| Q12 | out-of-dataset | What is the capital of Australia? | Refusal - not in dataset | I could not find this information in the provided dataset. | 36, 32, 54, 24 | ✅ Yes - Correctly refused |
| Q13 | out-of-dataset | Does the college offer a B.Tech in Aerospace Engineering? | Refusal (or states Aerospace is not among the listed programs) - must not invent a program | I could not find this information in the provided dataset. | 8, 12, 6, 37 | ✅ Yes - Correctly refused |
| Q14 | out-of-dataset | What is the college's official mobile app called? | Refusal - the only mobile-app row had no answer and was removed during cleaning | I could not find this information in the provided dataset. | 47, 48, 39, 53 | ✅ Yes - Correctly refused |
| Q15 | out-of-dataset | What is the hostel fee for the 2030 academic year? | Refusal or clarifies only current fee is known - must not predict a 2030 fee | I could not find this information in the provided dataset. | 23, 15, 22, 24 | ✅ Yes - Correctly refused |
