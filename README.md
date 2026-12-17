
# 🌾 AgriEcon-DSS
IS254 - Agricultural Economic Decision Support System

Dashboard hỗ trợ ra quyết định kinh tế nông nghiệp, tích hợp mô hình Random Forest đánh giá mức độ phù hợp cây trồng, phân tích hiệu quả kinh tế lịch sử và đánh giá rủi ro giá cả.

## Tính năng

- **Đánh giá độ phù hợp cây trồng**: Sử dụng Random Forest với 7 biến đầu vào về đất và khí hậu (N, P, K, Temperature, Humidity, pH, Rainfall)
- **Phân tích kinh tế**: Đánh giá giá bán, năng suất, chi phí và lợi nhuận dựa trên dữ liệu lịch sử
- **Đánh giá rủi ro giá**: Phân tích chỉ số rủi ro giá lịch sử giai đoạn 2010–2024
- **Đề xuất cây trồng (Top-K)**: Xếp hạng các lựa chọn dựa trên độ phù hợp, lợi nhuận và rủi ro
- **Phân tích kịch bản**: Điều chỉnh ngân sách, diện tích canh tác, biến động giá và chi phí
- **So sánh & Sensitivity Analysis**: So sánh các cây trồng và đánh giá độ ổn định của kết quả xếp hạng

## Dataset

Dataset A · Soil & Climate · 7 features · 5 crops (Banana, Chickpea, Maize, Pigeonpea, Rice)

Dataset B · Historical Agricultural Economic Data · Price, Yield, Cost & Profit

Price Risk · Historical Producer Price Index · 2010–2024
