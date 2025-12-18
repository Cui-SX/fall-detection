import os
from collections import Counter

txt_dir = r"D:\falldetectionnew\fall-detection-main\testdataset\c9beb-main\966966-main\yolo行人跌倒检测\label"

# 统计每个文件的行数
line_counts = []
multi_line_files = []

for txt_file in os.listdir(txt_dir):
    if txt_file.endswith('.txt'):
        txt_path = os.path.join(txt_dir, txt_file)
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            line_count = len([line for line in lines if line.strip()])  # 只统计非空行
            line_counts.append(line_count)
            
            if line_count > 1:
                multi_line_files.append((txt_file, line_count))

# 统计结果
total_files = len(line_counts)
single_line_files = line_counts.count(1)
zero_line_files = line_counts.count(0)
multi_line_count = len(multi_line_files)

print(f"总文件数: {total_files}")
print(f"只有1行的文件数: {single_line_files}")
print(f"空文件（0行）: {zero_line_files}")
print(f"多行文件数: {multi_line_count}")
print(f"\n行数分布: {Counter(line_counts)}")

if multi_line_files:
    print(f"\n前10个多行文件示例:")
    for filename, count in multi_line_files[:10]:
        print(f"  {filename}: {count}行")