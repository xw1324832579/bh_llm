import argparse
import json
import os
import sys
from collections import defaultdict

import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
# ========== 配置 ==========
# 需要区分 v1 / v2 的字段列表（字段名与 row_obj 中的 key 一致）
V1_V2_FIELDS = [
    "COT",
    "AI预测_留资时间区间",
    "AI预测_购车意图",
]

# 原始 Excel 列定义（包含所有字段，但输出时会自动拆分 v1/v2）
ORIGINAL_FIELDS = [
    "device_id",
    "未来30天是否成交",
    "未来30天是否留咨",
    "未来30天是否有im",
    "未来30天是否有交易属性行为点击",
    "无转化和交易行为",
    "留资时间差",
    "is_intention",
    "score_intention",
    "score_intention_mapping",
    "deal_stage",
    "used_car_deal_stage",
    "sku_price",
    "series_intent_top1_series_id",
    "series_intent_top1_score",
    "series_intent_top2_series_id",
    "series_intent_top2_score",
    "series_intent_top3_series_id",
    "series_intent_top3_score",
    "留资时间区间",
    "新车购车意图",
    "AI预测_留资时间区间",
    "AI预测_购车意图",
    "用户行为数据",
    "COT",
]

# ========== 留资标签数据 ==========
# 全局变量存储留资标签数据：device_id -> busi_type
liuzi_label = {}

def load_liuzi_labels(file_path='./data/split_liuzi.csv'):
    """加载留资标签数据，文件使用制表符分隔"""
    global liuzi_label
    if os.path.exists(file_path):
        try:
            # 尝试用制表符分隔读取
            df = pd.read_csv(file_path, sep='\t', dtype={'leads_device_id': str})
            # 构建 leads_device_id -> busi_type 的映射
            for _, row in df.iterrows():
                device_id = str(row.get('leads_device_id', '')).strip()
                busi_type = str(row.get('busi_type', '')).strip()
                if device_id:
                    liuzi_label[device_id] = busi_type
            print(f"✅ 已加载 {len(liuzi_label)} 条留资标签数据")
        except Exception as e:
            print(f"⚠️  加载留资标签失败: {e}")
    else:
        print(f"⚠️  留资标签文件不存在: {file_path}")

# 初始化加载留资标签
load_liuzi_labels()

# ========== 辅助函数 ==========
def _normalize_record(obj):
    if isinstance(obj, dict):
        return obj
    return {"_value": obj}

def _stringify_value(v):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)

def _try_parse_json(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if not isinstance(obj, str):
        return None
    text = obj.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    left = text.find("{")
    right = text.rfind("}")
    if left == -1 or right == -1 or right <= left:
        return None
    candidate = text[left:right+1]
    try:
        return json.loads(candidate)
    except Exception:
        return None

def parse_label(behavior_json, device_id=None):
    """
    从行为JSON中解析标签信息
    
    :param behavior_json: 行为JSON数据
    :param device_id: 设备ID，用于查询留资类型
    """
    # 从 behavior_json 中提取字段
    is_deal_7d = None
    is_lead_7d = None
    is_im_7d = None
    is_trade_click_7d = None
    no_conversion_7d = None
    date_diff = -1
    if behavior_json is not None:
        is_deal_7d = behavior_json.get('未来30天是否成交', None)
        is_lead_7d = behavior_json.get('未来30天是否留咨', None)
        is_im_7d = behavior_json.get('未来30天是否有im', None)
        is_trade_click_7d = behavior_json.get('未来30天是否有交易属性行为点击', None)
        no_conversion_7d = behavior_json.get('无转化和交易行为', None)
        liuzi_date_diff = behavior_json.get('未来30天留资时间差', -1)
        im_date_diff = behavior_json.get('未来30天im时间差', -1)
        click_date_diff = behavior_json.get('未来30天点击时间差', -1)
        im_click_date_diff = behavior_json.get('未来30天im+点击时间差', -1)
        
        # 取四个变量中大于零的最小值
        positive_values = [x for x in [liuzi_date_diff, im_date_diff, click_date_diff, im_click_date_diff] if x >= 0]
        date_diff = min(positive_values) if positive_values else -1
    # 判定标签等级
    intention_level = '低'
    if is_lead_7d == '是':
        intention_level = '高'
    
    # 根据date_diff计算留资时间区间
    try:
        if date_diff == -1:
            stay_time_interval = '30天以后'
        else:
            date_diff_int = int(date_diff)
            if  date_diff_int <= 10 and date_diff_int > 0:
                stay_time_interval = '1-10天'
            elif date_diff_int <= 20:
                stay_time_interval = '11-20天'
            elif date_diff_int <= 30:
                stay_time_interval = '21-30天'
            else:
                stay_time_interval = '30天以后'
    except Exception:
        stay_time_interval = '30天以后'
    
    # 从留资标签字典中获取 busi_type
    '''
    if device_id and str(device_id) in liuzi_label:
        if is_lead_7d=='是' and liuzi_label[str(device_id)]=='new_car_feiyu':
            intention_level = '高'
    '''
    return {
        '未来30天是否成交': is_deal_7d,
        '未来30天是否留咨': is_lead_7d,
        '未来30天是否有im': is_im_7d,
        '未来30天是否有交易属性行为点击': is_trade_click_7d,
        '无转化和交易行为': no_conversion_7d,
        '新车购车意图': intention_level,
        '留资时间差': date_diff,
        '留资时间区间': stay_time_interval,
    }

def load_exclude_device_ids(exclude_file='./data/device_ids_all.txt'):
    """加载需要排除的 device_id 列表"""
    exclude_ids = set()
    if os.path.exists(exclude_file):
        try:
            with open(exclude_file, 'r') as f:
                for line in f:
                    device_id = line.strip()
                    if device_id:
                        exclude_ids.add(device_id)
            print(f"✅ 已加载 {len(exclude_ids)} 个需要排除的 device_id")
        except Exception as e:
            print(f"⚠️  读取排除文件失败: {e}")
    else:
        print(f"ℹ️  排除文件 {exclude_file} 不存在，跳过排除")
    return exclude_ids


def parse_jsonl_to_dict(jsonl_path, exclude_ids=None):
    """
    读取单个 JSONL 文件，返回字典：device_id -> row_obj
    row_obj 包含 ORIGINAL_FIELDS 中定义的所有字段（包括 AI 字段和 COT）
    
    :param exclude_ids: 需要排除的 device_id 集合
    """
    result = {}
    bad_lines = 0
    total = 0
    excluded = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
            except Exception:
                bad_lines += 1
                continue
            
            # 获取 device_id
            device_id = str(obj.get('device_id', obj.get('用户设备 id', '')))
            
            # 检查是否需要排除
            if exclude_ids and device_id in exclude_ids:
                excluded += 1
                continue
            
                
            record = _normalize_record(obj)
            
            # 先提取 device_id
            device_id = record.get("device_id")
            if device_id is None:
                print(f"警告: {jsonl_path} 第 {line_num} 行缺少 device_id，跳过")
                continue
            
          
            label_obj = _try_parse_json(record.get("label"))
            label_dict = parse_label(label_obj, device_id)
            response_obj = _try_parse_json(record.get("response"))
            bh_obj = _try_parse_json(record.get("bh_1_json"))

            # 提取用户行为数据
            messages = record.get("messages")
            message_1_content = None
            if isinstance(messages, list) and len(messages) > 1 and isinstance(messages[1], dict):
                message_1_content = messages[1].get("content")

            # 提取车系意图
            series_top1 = bh_obj.get("series_intention_top1") if isinstance(bh_obj, dict) else None
            series_top2 = bh_obj.get("series_intention_top2") if isinstance(bh_obj, dict) else None
            series_top3 = bh_obj.get("series_intention_top3") if isinstance(bh_obj, dict) else None
            if device_id in result:
                print(f"警告: {jsonl_path} 中存在重复 device_id '{device_id}'，将覆盖之前的记录")

            row_obj = {
                "device_id": device_id,
                "未来30天是否成交": label_dict.get("未来30天是否成交") if isinstance(label_obj, dict) else None,
                "未来30天是否留咨": label_dict.get("未来30天是否留咨") if isinstance(label_obj, dict) else None,
                "未来30天是否有im": label_dict.get("未来30天是否有im") if isinstance(label_obj, dict) else None,
                "未来30天是否有交易属性行为点击": label_dict.get("未来30天是否有交易属性行为点击") if isinstance(label_obj, dict) else None,
                "无转化和交易行为": label_dict.get("无转化和交易行为") if isinstance(label_obj, dict) else None,
                "留资时间差": label_dict.get("留资时间差") if isinstance(label_obj, dict) else None,
                "is_intention": bh_obj.get("is_intention") if isinstance(bh_obj, dict) else record.get("is_intention"),
                "score_intention": bh_obj.get("score_intention") if isinstance(bh_obj, dict) else record.get("score_intention"),
                "score_intention_mapping": bh_obj.get("score_intention_mapping") if isinstance(bh_obj, dict) else record.get("score_intention_mapping"),
                "deal_stage": bh_obj.get("deal_stage") if isinstance(bh_obj, dict) else record.get("deal_stage"),
                "used_car_deal_stage": bh_obj.get("used_car_deal_stage") if isinstance(bh_obj, dict) else record.get("used_car_deal_stage"),
                "sku_price": bh_obj.get("sku_price") if isinstance(bh_obj, dict) else record.get("sku_price"),
                "series_intent_top1_series_id": (series_top1.get("series_id") if isinstance(series_top1, dict) else None),
                "series_intent_top1_score": (series_top1.get("score") if isinstance(series_top1, dict) else None),
                "series_intent_top2_series_id": (series_top2.get("series_id") if isinstance(series_top2, dict) else None),
                "series_intent_top2_score": (series_top2.get("score") if isinstance(series_top2, dict) else None),
                "series_intent_top3_series_id": (series_top3.get("series_id") if isinstance(series_top3, dict) else None),
                "series_intent_top3_score": (series_top3.get("score") if isinstance(series_top3, dict) else None),
                "留资时间区间": label_dict.get("留资时间区间") if isinstance(label_obj, dict) else None,
                "新车购车意图": label_dict.get("新车购车意图") if isinstance(label_obj, dict) else None,
                "AI预测_留资时间区间": response_obj.get("留资时间区间") if isinstance(response_obj, dict) else None,
                "AI预测_购车意图": ("低" if (isinstance(response_obj, dict) and response_obj.get("留资时间区间") == "30天以后") else "高") if isinstance(response_obj, dict) else None,
                "用户行为数据": message_1_content,
                "COT": record.get("think") or record.get("response") if isinstance(record, dict) else None,
            }
            result[device_id] = row_obj

    print(f"已读取 {jsonl_path}: 总行数={total}, 解析成功={len(result)}, 坏行={bad_lines}")
    return result

def build_output_fields():
    """构建输出 Excel 的列名列表：将 ORIGINAL_FIELDS 中的 V1_V2_FIELDS 替换为带 _v1/_v2 的列"""
    output_fields = []
    for f in ORIGINAL_FIELDS:
        if f in V1_V2_FIELDS:
            output_fields.append(f"{f}_v1")
            output_fields.append(f"{f}_v2")
        else:
            output_fields.append(f)
    return output_fields

def merge_and_export(v1_dict, v2_dict, output_xlsx):
    """
    合并两个字典，生成 Excel
    - 对于 V1_V2_FIELDS 中的字段，分别输出 _v1 / _v2 两列
    - 对于其他字段，优先取 v1 的值，若为 None 则取 v2 的值
    """
    from openpyxl import Workbook

    all_device_ids = set(v1_dict.keys()) | set(v2_dict.keys())
    if not all_device_ids:
        print("警告：两个文件均无有效记录，生成空 Excel")
    output_fields = build_output_fields()

    wb = Workbook(write_only=True)
    ws = wb.create_sheet(title="Sheet1")
    ws.append(output_fields)

    written = 0
    for device_id in sorted(all_device_ids):
        row_v1 = v1_dict.get(device_id)
        row_v2 = v2_dict.get(device_id)

        row_output = []
        for field in ORIGINAL_FIELDS:
            if field in V1_V2_FIELDS:
                v1_val = row_v1.get(field) if row_v1 else None
                v2_val = row_v2.get(field) if row_v2 else None
                row_output.append(_stringify_value(v1_val))
                row_output.append(_stringify_value(v2_val))
            else:
                # 优先 v1，其次 v2
                val = None
                if row_v1 is not None and field in row_v1 and row_v1[field] is not None:
                    val = row_v1[field]
                elif row_v2 is not None and field in row_v2 and row_v2[field] is not None:
                    val = row_v2[field]
                row_output.append(_stringify_value(val))
        ws.append(row_output)
        written += 1

    wb.save(output_xlsx)
    return {"output": output_xlsx, "total_devices": len(all_device_ids), "written_rows": written}

def evaluate_model(df, label_col, pred_col, model_name, label_mode=2):
    """返回分类报告和准确率"""
    valid = df[[label_col, pred_col]].dropna()
    if valid.empty:
        return None

    y_true = valid[label_col].astype(str)
    y_pred = valid[pred_col].astype(str)

    # 从意向等级中提取关键字段
    def extract_intent_level(level):
        if "高" in level:
            return "高"
        elif "低" in level:
            return "低"
        else:
            return level

    y_pred = y_pred.apply(extract_intent_level)

    expected = ["高", "低"]
    mask = y_true.isin(expected) & y_pred.isin(expected)
    if not mask.all():
        print(f"注意：{model_name} 存在非预期类别（高/低之外），已忽略 {sum(~mask)} 行")
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    if y_true.empty:
        return None

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=expected, output_dict=True, zero_division=0
    )
    
    # 统计每个类别的预测样本数
    pred_counts = {}
    for cls in expected:
        pred_counts[cls] = sum(y_pred == cls)
    
    return {
        "model": model_name,
        "accuracy": acc,
        "report": report,
        "support": len(y_true),
        "expected": expected,
        "pred_counts": pred_counts,
    }

def evaluate_model_by_prob(df, label_col, pred_col, prob_col, model_name, label_mode=2, threshold=35):
    """基于留资概率返回分类报告和准确率"""
    # 记录不合规样本
    invalid_samples = []
    
    # 检查并记录缺少必要列的样本
    missing_cols = df[df[[label_col, pred_col, prob_col]].isna().any(axis=1)]
    if not missing_cols.empty:
        print(f"注意：{model_name} 存在 {len(missing_cols)} 个样本缺少必要字段，已忽略")
        for idx, row in missing_cols.iterrows():
            invalid_samples.append({
                'device_id': row.get('device_id', '未知'),
                'reason': '缺少必要字段',
                'details': {
                    label_col: row.get(label_col),
                    pred_col: row.get(pred_col),
                    prob_col: row.get(prob_col)
                }
            })
    
    valid = df[[label_col, pred_col, prob_col]].dropna()
    if valid.empty:
        return None

    y_true = valid[label_col].astype(str)
    
    # 从留资概率中提取数值并根据阈值判断标签
    def extract_probability(prob_str):
        if isinstance(prob_str, str):
            # 提取数字部分
            import re
            match = re.search(r'\d+', prob_str)
            if match:
                return int(match.group())
        return None
    
    # 根据留资概率是否大于阈值来判断标签
    def get_pred_label(prob_str):
        prob = extract_probability(prob_str)
        if prob is not None:
            if prob >= threshold:
                return "高"
            else:
                return "低"
        return "低"  # 默认低

    y_pred = valid[prob_col].apply(get_pred_label)

    expected = ["高", "低"]
    mask = y_true.isin(expected) & y_pred.isin(expected)
    
    # 记录非预期类别的样本
    if not mask.all():
        unexpected_samples = valid[~mask]
        print(f"注意：{model_name} 存在非预期类别（高/低之外），已忽略 {sum(~mask)} 行")
        for idx, row in unexpected_samples.iterrows():
            invalid_samples.append({
                'device_id': row.get('device_id', '未知'),
                'reason': '非预期类别',
                'details': {
                    label_col: row.get(label_col),
                    'predicted_label': y_pred.loc[idx]
                }
            })
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    if y_true.empty:
        return None

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=expected, output_dict=True, zero_division=0
    )
    
    # 统计每个类别的预测样本数
    pred_counts = {}
    for cls in expected:
        pred_counts[cls] = sum(y_pred == cls)
    
    # 打印不合规样本
    if invalid_samples:
        print(f"\n{model_name} 不合规样本详情：")
        for sample in invalid_samples:
            print(f"  设备ID: {sample['device_id']}, 原因: {sample['reason']}, 详情: {sample['details']}")
    
    return {
        "model": model_name,
        "accuracy": acc,
        "report": report,
        "support": len(y_true),
        "expected": expected,
        "pred_counts": pred_counts,
    }

def print_tsv_table(results):
    """打印制表符分隔的表格，可直接复制到 Excel"""
    # 表头
    headers = ["模型", "类别", "精确率", "召回率", "F1分数", "样本数", "预测样本数"]
    print("\n" + ",".join(headers))
    for res in results:
        model = res["model"]
        expected = res.get("expected", ["高", "低"])
        pred_counts = res.get("pred_counts", {})
        for cls in expected:
            stats = res["report"].get(cls, {})
            precision = f"{stats.get('precision', 0):.4f}"
            recall = f"{stats.get('recall', 0):.4f}"
            f1 = f"{stats.get('f1-score', 0):.4f}"
            support = int(stats.get('support', 0))
            pred_count = pred_counts.get(cls, 0)
            print(f"{model},{cls},{precision},{recall},{f1},{support},{pred_count}")
        # 准确率行（用 Accuracy 作为类别名）
        acc = res["accuracy"]
        print(f"{model},Accuracy,{acc:.4f},,{res['support']}")
    print()  # 空行

def merge_and_export_multi(dict_list, output_xlsx):
    """
    合并多个字典，生成 Excel
    - 对于 V1_V2_FIELDS 中的字段，分别输出 _v1 / _v2 / _v3... 多列
    - 对于其他字段，优先取第一个字典的值，若为 None 则依次取后续字典的值
    """
    from openpyxl import Workbook

    all_device_ids = set()
    for d in dict_list:
        all_device_ids |= set(d.keys())
    
    if not all_device_ids:
        print("警告：所有文件均无有效记录，生成空 Excel")
    
    num_files = len(dict_list)
    output_fields = build_output_fields_multi(num_files)

    wb = Workbook(write_only=True)
    ws = wb.create_sheet(title="Sheet1")
    ws.append(output_fields)

    written = 0
    for device_id in sorted(all_device_ids):
        rows = [d.get(device_id) for d in dict_list]

        row_output = []
        for field in ORIGINAL_FIELDS:
            if field in V1_V2_FIELDS:
                for row in rows:
                    val = row.get(field) if row else None
                    row_output.append(_stringify_value(val))
            else:
                val = None
                for row in rows:
                    if row is not None and field in row and row[field] is not None:
                        val = row[field]
                        break
                row_output.append(_stringify_value(val))
        ws.append(row_output)
        written += 1

    wb.save(output_xlsx)
    return {"written": written, "num_files": num_files}


def build_output_fields_multi(num_files):
    """构建多文件输出的字段列表"""
    output_fields = []
    for field in ORIGINAL_FIELDS:
        if field in V1_V2_FIELDS:
            for i in range(num_files):
                output_fields.append(f"{field}_v{i+1}")
        else:
            output_fields.append(field)
    return output_fields


def main():
    parser = argparse.ArgumentParser(description="合并多个 JSONL 文件，按 device_id 对齐，支持多版本字段区分（COT 及全部 AI 预测字段）")
    parser.add_argument("jsonl_files", nargs="+", help="一个或多个 JSONL 文件（按顺序对应 _v1, _v2, _v3... 后缀）")
    parser.add_argument("--out", default=None, help="输出 Excel 文件路径（.xlsx）")
    args = parser.parse_args()
    # 固定使用二分类标签模式
    label_mode = 2

    # 检查所有输入文件是否存在
    for jsonl_file in args.jsonl_files:
        if not os.path.exists(jsonl_file):
            raise FileNotFoundError(f"文件不存在: {jsonl_file}")

    num_files = len(args.jsonl_files)
    print(f"共输入 {num_files} 个 JSONL 文件")

    # 加载需要排除的 device_id
    exclude_ids = load_exclude_device_ids()

    if args.out:
        output_path = args.out
    else:
        base_dir = os.path.dirname(args.jsonl_files[0]) or "."
        base_name = os.path.splitext(os.path.basename(args.jsonl_files[0]))[0]
        output_path = os.path.join(base_dir, f"{base_name}_merged.xlsx")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    # 解析所有JSONL文件（带排除逻辑）
    dicts = []
    for i, jsonl_file in enumerate(args.jsonl_files):
        print(f"正在解析第 {i+1} 个文件: {jsonl_file}...")
        dicts.append(parse_jsonl_to_dict(jsonl_file, exclude_ids))
    
    print("正在合并并写入 Excel...")
    stats = merge_and_export_multi(dicts, output_path)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    
    # 数据分析
    print("\n" + "=" * 60)
    print("【开始数据分析】")
    print(f"正在读取 {output_path} 进行分析...")
    
    try:
        import pandas as pd
        from sklearn.metrics import classification_report, accuracy_score
        
        df = pd.read_excel(output_path, engine="openpyxl")
        print(f"总行数：{len(df)}")
        
        # 评估所有模型
        results = []
        model_cols = []
        for i in range(num_files):
            col_name = f"AI预测_购车意图_v{i+1}"
            model_cols.append(col_name)
            model_name = f"模型{i+1}_v{i+1}"
            print(f"\n--- 评估 {model_name} ---")
            
            if col_name in df.columns:
                res = evaluate_model(df, "新车购车意图", col_name, model_name)
                if res:
                    results.append(res)
                    print(f"准确率 (Accuracy): {res['accuracy']:.4f}")
                    print("各分类指标：")
                    expected = res.get("expected", ["高", "低"])
                    pred_counts = res.get("pred_counts", {})
                    for cls in expected:
                        stats = res["report"].get(cls, {})
                        print(
                            f"  {cls} : precision={stats.get('precision',0):.4f}, recall={stats.get('recall',0):.4f}, "
                            f"f1={stats.get('f1-score',0):.4f}, support={int(stats.get('support',0))}, 预测样本数={pred_counts.get(cls, 0)}"
                        )
                    print(f"有效样本数: {res['support']}")
                else:
                    print(f"无法评估 {model_name}")
            else:
                print(f"警告：缺少列 {col_name}，跳过评估")
        
        # 模型1_结合投票：对于模型1推错的样本，用其他模型投票
        if num_files > 1 and "AI预测_购车意图_v1" in df.columns and "新车购车意图" in df.columns:
            print(f"\n--- 计算 模型1_结合投票 ---")
            
            def vote_correction(row):
                model1_pred = row["AI预测_购车意图_v1"]
                true_label = row["新车购车意图"]
                
                # 如果模型1预测正确，直接使用模型1的结果
                if model1_pred == true_label:
                    return model1_pred
                
                # 如果模型1预测错误，收集其他模型的投票
                votes = []
                for i in range(1, num_files):
                    col_name = f"AI预测_购车意图_v{i+1}"
                    if pd.notna(row[col_name]):
                        votes.append(row[col_name])
                
                if not votes:
                    return model1_pred
                
                # 统计投票
                vote_counts = {}
                for v in votes:
                    vote_counts[v] = vote_counts.get(v, 0) + 1
                
                # 取票数大于一半的结果
                total_votes = len(votes)
                max_count = max(vote_counts.values())
                winners = [k for k, v in vote_counts.items() if v == max_count]
                
                # 如果票数持平（多个类别票数相同且都是最高），取模型1的结果
                if len(winners) > 1 or max_count <= total_votes / 2:
                    return model1_pred
                else:
                    return winners[0]
            
            # 计算投票结果
            df["模型1_结合投票"] = df.apply(vote_correction, axis=1)
            
            # 计算样本难度标签（仅对模型1预测错误的样本）
            def calculate_difficulty(row):
                model1_pred = row["AI预测_购车意图_v1"]
                true_label = row["新车购车意图"]
                
                # 如果模型1预测正确，不需要难度标签
                if model1_pred == true_label:
                    return "无"
                
                # 统计其他模型的正确率
                correct_count = 0
                total_other = 0
                
                for i in range(1, num_files):
                    col_name = f"AI预测_购车意图_v{i+1}"
                    if pd.notna(row[col_name]):
                        total_other += 1
                        if row[col_name] == true_label:
                            correct_count += 1
                
                if total_other == 0:
                    return "无"
                
                accuracy = correct_count / total_other
                if accuracy >= 0.75:
                    return "极易"
                elif accuracy >= 0.5:
                    return "易"
                elif accuracy >= 0.25:
                    return "难"
                else:
                    return "极难"
            
            df["样本难度标签"] = df.apply(calculate_difficulty, axis=1)
            
            # 将投票结果保存到Excel
            print("正在将投票结果写入Excel...")
            # 将 device_id 转换为字符串类型，防止 Excel 将大整数识别为数字导致精度丢失
            if 'device_id' in df.columns:
                df['device_id'] = df['device_id'].astype(str)
            df.to_excel(output_path, index=False, engine="openpyxl")
            print(f"投票结果已保存到: {output_path}")
            
            # 评估投票结果
            print(f"\n--- 评估 模型1_结合投票 ---")
            res = evaluate_model(df, "新车购车意图", "模型1_结合投票", "模型1_结合投票")
            if res:
                results.append(res)
                print(f"准确率 (Accuracy): {res['accuracy']:.4f}")
                print("各分类指标：")
                expected = res.get("expected", ["高", "低"])
                pred_counts = res.get("pred_counts", {})
                for cls in expected:
                    stats = res["report"].get(cls, {})
                    print(
                        f"  {cls} : precision={stats.get('precision',0):.4f}, recall={stats.get('recall',0):.4f}, "
                        f"f1={stats.get('f1-score',0):.4f}, support={int(stats.get('support',0))}, 预测样本数={pred_counts.get(cls, 0)}"
                    )
                print(f"有效样本数: {res['support']}")
            else:
                print("无法评估 模型1_结合投票")
        else:
            print("\n--- 跳过模型1_结合投票：需要至少2个模型且存在模型1的预测列 ---")
        
        # 评估score_intention作为树模型的打分
        print(f"\n--- 评估 树模型 (score_intention) ---")
        if 'score_intention' in df.columns:
            # 过滤掉score_intention为空的样本
            score_valid = df[df['score_intention'].notna()]
            if not score_valid.empty:
                # 准备真实标签和预测标签
                y_true = score_valid['新车购车意图'].astype(str)
                # 根据阈值0.5计算预测标签
                y_pred = (score_valid['score_intention'] > 0.5).astype(str).replace({'True': '高', 'False': '低'})
                
                # 过滤非预期类别
                expected = ["高", "低"]
                mask = y_true.isin(expected) & y_pred.isin(expected)
                if not mask.all():
                    print(f"注意：树模型存在非预期类别（高/低之外），已忽略 {sum(~mask)} 行")
                    y_true = y_true[mask]
                    y_pred = y_pred[mask]
                
                if not y_true.empty:
                    # 计算评估指标
                    acc = accuracy_score(y_true, y_pred)
                    report = classification_report(
                        y_true, y_pred, labels=expected, output_dict=True, zero_division=0
                    )
                    
                    # 统计每个类别的预测样本数
                    pred_counts = {}
                    for cls in expected:
                        pred_counts[cls] = sum(y_pred == cls)
                    
                    # 打印评估结果
                    print(f"准确率 (Accuracy): {acc:.4f}")
                    print("各分类指标：")
                    for cls in expected:
                        stats = report.get(cls, {})
                        print(
                            f"  {cls} : precision={stats.get('precision',0):.4f}, recall={stats.get('recall',0):.4f}, "
                            f"f1={stats.get('f1-score',0):.4f}, support={int(stats.get('support',0))}, 预测样本数={pred_counts.get(cls, 0)}"
                        )
                    print(f"有效样本数: {len(y_true)}")
                    
                    # 将树模型结果添加到结果列表
                    tree_result = {
                        "model": "树模型_score_intention",
                        "accuracy": acc,
                        "report": report,
                        "support": len(y_true),
                        "expected": expected,
                        "pred_counts": pred_counts,
                    }
                    results.append(tree_result)
                else:
                    print("无法评估树模型：有效样本为空")
            else:
                print("无法评估树模型：score_intention列存在但无有效数据")
        else:
            print("无法评估树模型：Excel中缺少score_intention列")
            
            
        # 打印 TSV 表格（可复制到 Excel）
        if results:
            print("\n" + "=" * 60)
            print("【可直接复制到 Excel 的表格（逗号分隔）】")
            print_tsv_table(results)
                
            # 可选：打印 F1 公式解释
            print("\n【F1 分数说明】")
            print("F1 = 2 * (精确率 * 召回率) / (精确率 + 召回率)，是精确率和召回率的调和平均数。")
            print("取值范围 [0,1]，越高表示模型在该类别上的综合性能越好。")
            
    except ImportError as e:
        print(f"缺少依赖库，请安装：pip install pandas scikit-learn openpyxl")
    except Exception as e:
        print(f"数据分析失败：{e}")

if __name__ == "__main__":
    main()