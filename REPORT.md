# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Dau Hoang Minh

**MSSV:** 2A202604011

**Provider / model:** `LLM_PROVIDER=anthropic`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. Mọi hệ thống dùng chung `llm.chat()` và `generate()`, cùng prompt, cùng model, cùng `max_tokens`. Chỉ có context là khác nhau, nên chênh lệch kết quả đến từ cách lấy tri thức. Token của các thread song song được `llm.imap` cộng vào bộ đếm `Usage` của thread đã gọi (hàm `_merge`), nên được tính đúng vào câu hỏi đó.
2. Metadata gồm `url, title, section, prev, next, links, symbols`. `prev/next` tạo cạnh `NEXT`. `links` tạo cạnh `LINKS_TO` và là nguồn của tool `follow_links` (Part 3). `symbols` tạo node `sym:` cùng cạnh `MENTIONS/MEMBER_OF` (Part 5) và làm seed cho GraphRAG (Part 6).
3. Có 6 loại câu: single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Em đoán flat sẽ thua ở multi_hop, cross_component và conflict vì cần nhiều trang. Kết quả ở mục 7 cho thấy em đoán chưa đúng.

## 1. Khám phá corpus

| Section        | Số trang | Section            | Số trang |
| -------------- | --------- | ------------------ | --------- |
| timeline-js    | 24        | installing         | 10        |
| timeline-react | 21        | basics             | 8         |
| examples       | 13        | best-practices     | 7         |
| features       | 12        | integrations       | 6         |
| about          | 5         | graph-nexus / site | 3 / 1     |

Dài nhất: `timeline-js-api` (41 246 ký tự). Ngắn nhất: `examples-teammessages` (105 ký tự). Có 16 cặp gần trùng, đều là `timeline-react-*` với `timeline-js-*`. Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8).

Corpus khó cho retrieval theo chunk vì ba lý do. 45/110 trang Timeline gần như chép nhau nên dễ chiếm chỗ trong top-k. Thông tin nằm rải ở nhiều trang (phụ thuộc của PDF export có ở 4 trang). Tài liệu còn tự mâu thuẫn (PDF "no dependency" nhưng trang khác nói cần PDFKit).

## 2. Chunking, BM25, flat RAG

Gold-page recall top-6 trên 23 câu có gold: `fixed` 0,920, `heading` 0,935.

| Câu | Gold page                                         | `fixed` recall | `heading` recall |
| ---- | ------------------------------------------------- | ---------------- | ------------------ |
| q01  | integrations-webgl                                | 1,00             | 1,00               |
| q09  | basics-map-mode, basics-combos                    | 0,50             | 0,50               |
| q10  | features-3d-view, basics-map-mode                 | 0,50             | 0,50               |
| q11  | pdf-export, about-security, third-party-libraries | 0,67             | 1,00               |
| q18  | about-deprecation-process, installing-upgrading   | 0,50             | 0,50               |

Breadcrumb (`PDF Export > Dependencies`) đưa tên trang vào mọi chunk. Nhờ vậy đoạn "None. The PDF writer is built into Nexus" vẫn khớp với câu hỏi về PDF export, và heading lấy được trang `pdf-export` ở q11 còn fixed thì không.

Tokenizer tách `GraphNexus.webGLSupport` thành `graph, nexus, web, gl, support…`, nên câu hỏi viết bằng lời thường vẫn khớp với tên API viết liền.

## 3. Agentic loop

| Câu                       | Số bước | Chuỗi hành động                                           | Dừng vì                                      |
| -------------------------- | ---------- | ------------------------------------------------------------- | ---------------------------------------------- |
| q01                        | 1          | answer                                                        | judge thấy đủ                               |
| q25 (có `follow_links`) | 4          | search → follow_links(graph-nexus) → open_page → open_page | hết `max_steps`, trả lời "does not cover" |
| q24                        | 4          | 4 lần search                                                 | hết `max_steps`, từ chối trả lời        |

Có 21/25 câu dừng ngay bước 1. So với flat, agentic dùng 2,4 lời gọi mỗi câu (flat dùng 1), token vào gấp 2,3 lần và chậm gấp 1,9 lần (5,05 s so với 2,60 s). Chi phí mỗi câu vẫn bằng flat (0,0054 USD), vì các lời gọi thêm chạy trên Haiku, rẻ hơn Sonnet khoảng 20 lần.

## 4. Compiled wiki

Dòng CONFLICT về PDF (trong `_lint.md`, chủ đề `export`): `CONFLICT: PDF export needs no dependency because the PDF writer is built into Nexus [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]`.

Em kiểm tra trên trang gốc thì đúng là có mâu thuẫn. `features-pdf-export`, mục Dependencies, ghi "None. The PDF writer is built into Nexus", còn `third-party-libraries` dòng 25 và `about-security` dòng 27 đều ghi phải dùng PDFKit.

Lần chạy đầu em để `max_tokens=2000` nên 20/22 bài bị cắt trước mục Conflicts và không thấy mâu thuẫn này. Tăng lên 8000 thì wiki tìm ra được.

Chi phí index wiki: 132 lời gọi, 321 079 token vào / 140 884 token ra, 1,10 USD.

## 5. Knowledge graph

| Lớp          | Node / quan hệ                                                                                                                  | Số lượng |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| deterministic | Page 110, Section 11, Symbol 266, Object 11                                                                                      | 398 node    |
| deterministic | MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95                                                               | 1 242 cạnh |
| llm           | Feature 229, Option 139, Value 92, Method 76, Component 67, Library 58, Mode 39, Event 28                                        | 728 node    |
| llm           | CONFIGURED_BY 246, REQUIRES 233, PART_OF 148, DEFAULT_IS 98, ALTERNATIVE_TO 76, IGNORES 48, INCOMPATIBLE_WITH 46, REPLACED_BY 25 | 920 cạnh   |
| derived       | MENTIONED_IN 1 257, RELATED 656                                                                                                  | 1 913 cạnh |

- Tỉ lệ triple bị loại: sai ontology 0%, sai evidence 0% (giữ 920/920). Sonnet bám ontology rất tốt nên bộ lọc gần như không phải loại gì.
- 3 triple hữu ích nhất: `map mode -[INCOMPATIBLE_WITH]-> 3D view` (trả lời q10), `combo().open -[INCOMPATIBLE_WITH]-> map mode` (q09), `closed groups -[REPLACED_BY]-> lens` (q13).
- Triple sai lọt lưới: `Nexus source code obfuscation -[INCOMPATIBLE_WITH]-> source maps`, evidence "Ensure you are not deploying source maps…". Trang gốc chỉ khuyên không phát hành source map, không nói hai thứ không dùng chung được. Nó lọt vì `evidence_ok` chỉ kiểm tra câu trích có thật trong trang, không kiểm tra câu đó có ủng hộ quan hệ kia không.

## 6. GraphRAG

- q11: subgraph có 173 node, context lấy 6 trang, trong đó có đủ 3/3 trang gold. Top-6 của flat cũng có đủ 3/3 gold. Nhưng cả graph lẫn flat đều chỉ được 0,5 vì model vẫn chọn "cần PDFKit" mà không nêu mâu thuẫn. Chỉ wiki được 1 điểm, vì dòng CONFLICT có sẵn trong context.
- Bỏ hub cut-off: subgraph tăng từ 173 lên 340 node, từ 366 lên 937 cạnh. Câu trả lời q11 không đổi, vì `textualize` chỉ lấy 40 fact tốt nhất, nên vẫn chọn đúng 6 trang cũ.

## 7. Benchmark

| system      | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
| ----------- | -------- | ---------------- | ----------- | --------- | --------------- | -------------- | ------ |
| closed_book | 12%      | 0%               | 5.24        | 1.0       | 80 / 495        | 0.0051         | 0      |
| flat        | 94%      | 93%              | 2.60        | 1.0       | 1583 / 227      | 0.0054         | 0      |
| agentic     | 96%      | 92%              | 5.05        | 2.4       | 3676 / 474      | 0.0054         | 0      |
| wiki        | 70%      | 98%              | 2.89        | 1.0       | 3321 / 252      | 0.0092         | 0      |
| graph       | 86%      | 94%              | 2.85        | 1.0       | 4486 / 264      | 0.0116         | 0      |
| hybrid      | 88%      | 98%              | 2.71        | 1.0       | 4690 / 251      | 0.0119         | 0      |

| Loại câu          | flat | agentic | wiki | graph | hybrid |
| ------------------- | ---- | ------- | ---- | ----- | ------ |
| single_hop (13)     | 100% | 100%    | 73%  | 96%   | 92%    |
| multi_hop (4)       | 88%  | 88%     | 75%  | 75%   | 75%    |
| cross_component (3) | 100% | 100%    | 50%  | 67%   | 100%   |
| aggregation (2)     | 75%  | 100%    | 25%  | 75%   | 75%    |
| conflict (1)        | 50%  | 50%     | 100% | 50%   | 50%    |
| unanswerable (2)    | 100% | 100%    | 100% | 100%  | 100%   |

1. Flat và agentic thắng gần hết các loại câu, vì câu hỏi thường có tên API cụ thể nên BM25 tìm rất trúng. Agentic thắng aggregation: ở q07 nó tự search thêm `Graph.betweenness` nên đủ cả ba độ đo, còn flat bỏ sót. Wiki chỉ thắng conflict (q11). Trên nhóm câu khó, graph được 69%, hybrid 81%, flat 88%, nên graph không thắng.
2. Recall không giải thích được accuracy. Wiki có recall cao nhất (98%) nhưng accuracy chỉ 70%, với 11 câu recall 1,0 mà vẫn sai hoặc thiếu. Lý do là bài wiki chỉ tóm tắt, chi tiết bị mất (ở q04, bài `combos` không còn nhắc "lens/grid"). Flat cũng có q11 recall 1,0 mà vẫn chỉ được 0,5.
3. Điểm hoà vốn tính theo `chi phí index ≤ N × (cost/q flat − cost/q hệ thống)`. Wiki (0,0092) và graph (0,0116) đều đắt hơn flat (0,0054) mỗi câu, vì context dài hơn. Hiệu số âm nên không bao giờ hoà vốn so với flat. So với cách nhồi cả corpus vào prompt thì khác. Corpus khoảng 444 000 ký tự, tức khoảng 111 000 token (lab ước tính 4 ký tự ≈ 1 token), nên mỗi câu tốn khoảng 111 000 × 2 USD / 1M ≈ 0,22 USD tiền token vào của Sonnet. Khi đó wiki hoà vốn sau 1,10 / (0,22 − 0,0092) ≈ 5 câu, còn graph sau 1,47 / (0,22 − 0,0116) ≈ 7 câu.
4. Em kiểm tra tay 5 câu (flat-q11, graph-q14, wiki-q21, graph-q03, hybrid-q17) và đồng ý với judge 5/5. Judge cùng model với generator nên có thể ưu ái cách viết của chính nó và thích câu dài. 5 câu em chọn đều là câu bị trừ điểm, nên em chưa kiểm được trường hợp judge chấm quá rộng tay.
5. Bootstrap 1000 lần (CI 95% của hiệu accuracy): agentic − flat = +2 [0; +6], graph − flat = −8 [−18; 0], wiki − flat = −24 [−40; −8]. Chỉ có wiki kém flat là chắc chắn. Các chênh lệch dưới khoảng 10 điểm % chưa đủ bằng chứng.

Giới hạn: chỉ 25 câu (conflict có 1 câu), mỗi hệ thống chạy một lần, judge cùng model với generator, giá token là giá niêm yết của Anthropic.

## Bonus: Global summaries

Em làm thêm global search theo kiểu GraphRAG (`kb/global_rag.py`). Đầu tiên em chia knowledge graph thành 28 cộng đồng bằng `louvain_communities` (bỏ các cạnh cấu trúc, cạnh LLM tính trọng số 2, `resolution=1.5`, vì 1.0 cho ra một cụm 199 node quá rộng). Sau đó Sonnet viết một bản tóm tắt có trích `[slug]` cho mỗi cộng đồng. Khi có câu hỏi, em lấy 5 bản tóm tắt khớp nhất theo BM25 làm context. Chi phí index thêm 28 lời gọi, 0,48 USD.

Trên 2 câu aggregation, global được 50%. Ở q07 global được 1 điểm (flat chỉ 0,5), vì cộng đồng "Graph Centrality" tóm tắt cả năm độ đo centrality trong một chỗ, trong đó có đủ ba độ đo mà q07 hỏi (betweenness, PageRank, eigencentrality) kèm thông tin về hướng link, đúng kiểu câu hỏi tổng hợp mà global search mạnh. Ở q21 global bị 0 điểm: danh sách ngôn ngữ WebGL không hỗ trợ có trong trang gốc, nhưng không thành triple nào vì ontology không có quan hệ phù hợp. Vì vậy thông tin này không vào được bản tóm tắt nào.

Trên cả 25 câu, global chỉ đạt 54% với 0,0146 USD/câu, đắt nhất trong các hệ thống. Recall 100% của nó không có ý nghĩa nhiều, vì mỗi lần trả lời context trích trung bình 29 trang. Em rút ra là tóm tắt cộng đồng chỉ giữ được những gì đã đi vào graph, nên nó hợp để bổ sung cho câu hỏi tổng hợp chứ không thay được flat.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, em sẽ chọn flat RAG chia chunk theo heading, thêm một vòng agentic dùng model rẻ làm judge, vì flat đã đạt 94% với 0,0054 USD/câu. Agentic hơn 2 điểm phần trăm accuracy (chỉ nhờ câu q07) với cùng chi phí nhưng chậm gấp đôi, và với 25 câu thì chênh lệch này chưa đủ chắc chắn."*

Wiki và graph tốn 1,1–1,5 USD index mà mỗi câu còn đắt hơn flat, nên em không dùng làm hệ thống trả lời chính. Tuy vậy, bước biên dịch wiki đáng giữ để chạy offline tìm mâu thuẫn trong tài liệu, vì chỉ nó phát hiện được lỗi PDF.
