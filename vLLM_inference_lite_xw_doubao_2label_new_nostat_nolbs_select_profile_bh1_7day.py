import asyncio
import aiohttp
import argparse
import os
import json
import time
import datetime
import traceback
import pandas as pd
import tqdm
import uuid
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import openai

# 允许 vLLM 加载超出 config.json 中预设的上下文长度
# os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# ==========================================
# 1. 统一配置参数模块
# ==========================================
class Config:
    # 数据与模型路径
    #DATA_PATH = '/mlx_devbox/users/xuwen.hope__dcar/playground/project/cot_new/data/0310_neg_processed.csv'
    DATA_PATH = './data/0306_waihu_307.csv'#'./data/0306.csv'#'./data/0312_sample_500_val.data'#'./data/0311_sample_4000.data'#'./data/0312_sample_500_val.data'#'./data/0312_sample_200_val.data'#'./data/0311_sample_4000.data'#'./data/0310_sample_200_tesla_noim2.data'#'data/281475050069207.xlsx'#'./data/0310_sample_200.data'#'./data/0310_sample_200.data'#'/mnt/bn/user-understanding-hl/data/0310.data'
    MODEL_DIR = '/mnt/bn/user-understanding-hl/models'
    MODEL_NAME = "ep-20260209155522-2nm6s"
    API_BASE_URL = 'https://ark.cn-beijing.volces.com/api/v3'
    API_KEY = os.getenv("DOUBAO_API_KEY") or os.getenv("ARK_API_KEY") or "638cd057-8229-443e-9f58-86cce1a8880a"
    API_URL_128 = "https://sd71lpcnv14nc0vmdmbp0.apigateway-cn-beijing.volceapi.com/mlp/s-20260319114653-fctkg-mr-ckl7f/v1/chat/completions"
    API_KEY_128 = os.getenv("DOUBAO_API_KEY_128") or os.getenv("DOUBAO_API_KEY") or os.getenv("ARK_API_KEY") or API_KEY
    MODEL_NAME_128 = "llm128"
    # 397推理方案
    API_URL_397 = "https://sd70v8cm40c7ml0c73pt0.apigateway-cn-beijing.volceapi.com/v1/chat/completions"
    API_KEY_397 = os.getenv("DOUBAO_API_KEY_397") or os.getenv("DOUBAO_API_KEY") or os.getenv("ARK_API_KEY") or API_KEY
    MODEL_NAME_397 = "llm397"
    # qwen模型配置
    QWEN_MODEL_NAME = "Qwen3-8B"#"Qwen3-8B-sft"
    QWEN_MODEL_PATH = "/mnt/bn/user-understanding-hl/models/Qwen3-8B"#'../../project/LLaMA-Factory/saves/lora/doubbao_4_label_Qwen8B-lora800/'#os.path.join(MODEL_DIR, QWEN_MODEL_NAME)
    
    # deepseek模型配置
    MODEL_NAME_DEEPSEEK = "ep-20260428174513-qjv4x"
    API_KEY_DEEPSEEK = os.getenv("DEEPSEEK_API_KEY") or "ark-e7f75057-76f3-411e-9823-74bf33df2f32-80ceb"
    
    # deepseekv4模型配置
    MODEL_NAME_DEEPSEEKV4 = "deepseekv4"
    API_URL_DEEPSEEKV4 = "https://sd7mc12r6vuqd8q8dqqp0.apigateway-cn-beijing.volceapi.com/v1/chat/completions"
    API_KEY_DEEPSEEKV4 = os.getenv("DEEPSEEKV4_API_KEY") or "<API KEY>"
    
    # glm模型配置
    MODEL_NAME_GLM = "ep-20260428174703-n8t7p"
    API_KEY_GLM = os.getenv("GLM_API_KEY") or "ark-e7f75057-76f3-411e-9823-74bf33df2f32-80ceb"
    
    # gemini模型配置
    MODEL_NAME_GEMINI = "gemini-3.1-p"
    API_KEY_GEMINI = os.getenv("GEMINI_API_KEY") or "fpSiIrEDfMVqfxkfPyb9vimEDCi6d9u4"
    GEMINI_API_BASE = "https://aidp.bytedance.net/api/modelhub/online/v2/crawl"
    
    # gpt模型配置
    MODEL_NAME_GPT = "gpt-5.4-2026-03-05"#"gpt-5.4-2026-03-05"
    API_KEY_GPT = os.getenv("GPT_API_KEY") or "fpSiIrEDfMVqfxkfPyb9vimEDCi6d9u4"
    GPT_API_BASE = "https://aidp.bytedance.net/api/modelhub/online/responses"
    
    MAX_CONCURRENT = 8
    TIMEOUT = 120
    
    # 业务参数
    DATE_VERSION = 'v_1w'
    PROMPT_VERSION = 'v3'
    CURRENT_DATE = '20260306'#'20260312'#'20260311'
    BEFORE_DATE_RANGE = 360
    AFTER_DATE_RANGE = 0
    OUTPUT_DATE = datetime.datetime.now().strftime("%Y%m%d-%H-%M-%S")  # 使用 YYYYMMDD-HH-mm-ss 格式精确到秒
    
    # 推理参数
    BATCH_SIZE = 16
    MAX_TOKENS = 8192
    
    @classmethod
    def get_model_path(cls):
        return os.path.join(cls.MODEL_DIR, cls.MODEL_NAME)
        
    @classmethod
    def get_output_file(cls, version="ori"):
        return  f'res_noprob_waihu307_lz/{version}_{cls.OUTPUT_DATE}_{os.path.basename(cls.DATA_PATH)}.jsonl'
    #f'res_val/batch_test_res_{cls.DATE_VERSION}_{model_name}_{cls.PROMPT_VERSION}_{cls.OUTPUT_DATE}_vllm_batch_2label_xw_fix1_nodesc_add_chain_explain_miss_nostat_reflect_liuzi_thought_lite_tesla_noim2_dy_dcd_score_7day_class4.jsonl'
    #'res_val/batch_test_res_v_1w_Qwen3-8B-sft_v3_20260427-13-20-32_vllm_batch_2label_xw_fix1_nodesc_add_chain_explain_miss_nostat_reflect_liuzi_thought_lite_tesla_noim2_dy_dcd_score_7day_class4.jsonl'#
    #'res/batch_test_res_v_1w_ep-20260209155522-2nm6s_v3_20260422-20-14-51_vllm_batch_2label_xw_fix1_nodesc_add_chain_explain_miss_nostat_reflect_liuzi_thought_lite_tesla_noim2_dy_dcd_score_7day.jsonl'
    #f'res/batch_test_res_{cls.DATE_VERSION}_{model_name}_{cls.PROMPT_VERSION}_{cls.OUTPUT_DATE}_vllm_batch_2label_xw_fix1_nodesc_add_chain_explain_miss_nostat_reflect_liuzi_thought_lite_tesla_noim2_dy_dcd_score_7day.jsonl'


# ==========================================
def parse_event_to_time_seq(date_list_str, row):
    date_seq = {
        
    }
    for date in date_list_str:
        date_seq[date] = {}
        
    # device_id = row['device_id']
    # dy_device_id = row['dy_device_id']

    # print(row['scene_stats_list'])
    scene_stats_list = row.get('scene_stats_list', None)    
    try:
        scene_stats_list = json.loads(scene_stats_list)
        for scene_stats in scene_stats_list:
            date = scene_stats.get('date', None)
            if date is not None and date not in date_seq:
                continue
            scene_stat_str_list = []
            scene_stats = scene_stats.get('scene_stats', None)
            if scene_stats is None:
                continue
            # print(scene_stats['scene_stats'])
            for scene_stat in json.loads(scene_stats):
                scene_name = scene_stat.get('scene_name', None)
                if scene_name in ["二手车车源卡片", "二手车tab中车源sku卡片筛选项", "二手车tab中车源sku卡片"]:
                    continue
                series_name = scene_stat.get('关联车系', None)
                channel_name = scene_stat.get('关联品牌', None)
                query_content = scene_stat.get('搜索词', None)
                cnt = scene_stat.get('cnt', None)
                if query_content is None:
                    scene_stat_str = f'{scene_name},关联品牌：{channel_name},关联车系：{series_name},次数：{cnt}'
                else:
                    scene_stat_str = f'{scene_name},搜索词：{query_content},关联品牌：{channel_name},关联车系：{series_name},次数：{cnt}'
                scene_stat_str_list.append(scene_stat_str)
            date_seq[date]['操作app重要场景'] = scene_stat_str_list
    except Exception as e:
        pass


    clue_list_json = row.get('clue_list', None)
    try:
        clue_info_list = json.loads(clue_list_json)
        for clue_info in clue_info_list:
            date = clue_info.get('线索创建日期', None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '懂车帝线索信息' not in date_seq[date]:
                date_seq[date]['懂车帝线索信息'] = []
            date_seq[date]['懂车帝线索信息'].append({
                # '加密手机号': clue_info['加密手机号'],
                '线索车系': clue_info['线索车系'],
                '线索品牌': clue_info['线索品牌'],
                '线索品牌渠道': clue_info['线索品牌渠道'],
                '线索城市': clue_info['线索城市']
            })
        # [{"加密手机号":"@LFOOKRio7No84tY+gzENILWwYY+kUldZLweGNU6w+sE=","线索创建日期":"2025-08-14","线索车系":"捷豹XEL","线索品牌":"捷豹","线索品牌渠道":"捷豹路虎","线索城市":"孝感"}]
    except:
        pass


    dy_feiyu_clue = row.get('dy_feiyu_clue', None)
    # print(dy_feiyu_clue)
    try:
        dy_feiyu_clue_list = json.loads(dy_feiyu_clue).get('用户抖音线索',[])
        for dy_feiyu_clue_date in dy_feiyu_clue_list:
            date = dy_feiyu_clue_date['日期']
            if date not in date_seq:
                continue
            if '抖音线索' not in date_seq[date]:
                date_seq[date]['抖音线索'] = []
            date_seq[date]['抖音线索'].append({
                '车系名称': dy_feiyu_clue_date['车系名称'],
                '品牌名称': dy_feiyu_clue_date['品牌名称'],
                '抖音线索数': dy_feiyu_clue_date['抖音线索数']
            })
    except:
        pass


    # # 二手车C2线索
    app_c2_clue_json = row.get('app_c2_clue_json', None)
    try:
        app_c2_clue_list = json.loads(app_c2_clue_json)
        for app_c2_clue_date in app_c2_clue_list:
            date = app_c2_clue_date.get('日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '二手车买车线索' not in date_seq[date]:
                date_seq[date]['二手车买车线索'] = []
            date_seq[date]['二手车买车线索'].append({
                '车系': app_c2_clue_date.get('车系',None)
            })
    except:
        pass


    dy_c2_clue_json = row.get('dy_c2_clue_json', None)
    try:
        dy_c2_clue_list = json.loads(dy_c2_clue_json)
        for dy_c2_clue_date in dy_c2_clue_list:
            date = dy_c2_clue_date.get('日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '二手车C2线索' not in date_seq[date]:
                date_seq[date]['抖音二手车C2线索'] = []
            date_seq[date]['抖音二手车C2线索'].append({
                '车系': dy_c2_clue_date.get('车系',None)
            })
    except:
        pass


    # # 二手车C1线索
    app_c1_clue_json = row.get('app_c1_clue_json', None)
    try:
        app_c1_clue_list = json.loads(app_c1_clue_json)
        for app_c1_clue_date in app_c1_clue_list:
            # print(app_c1_clue_date)
            date = app_c1_clue_date.get('日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '二手车卖车线索' not in date_seq[date]:
                date_seq[date]['二手车卖车线索'] = []
            date_seq[date]['二手车卖车线索'].append({
                '车系': app_c1_clue_date.get('车系',None)
            })
    except:
        pass


    app_c2_deal_json = row.get('app_c2_deal_json', None)
    try:
        app_c2_deal_list = json.loads(app_c2_deal_json)
        for app_c2_deal_date in app_c2_deal_list:
            date = app_c2_deal_date.get('日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '二手车C2成交' not in date_seq[date]:
                date_seq[date]['二手车C2成交'] = []
            date_seq[date]['二手车C2成交'].append({
                '车系': app_c2_deal_date.get('车系',None)
            })
    except:
        pass


    cps_deal_json = row.get('cps_deal_info', None)
    try:
        cps_deal_list = json.loads(cps_deal_json)
        for cps_deal_date in cps_deal_list:
            date = cps_deal_date.get('cps成交日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            date_seq[date]['cps成交'] = {
                '成交经销商': cps_deal_date.get('成交经销商',None),
                '成交品牌渠道': cps_deal_date.get('成交品牌渠道',None),
                '成交车系': cps_deal_date.get('成交车系',None),
                '成交品牌': cps_deal_date.get('成交品牌',None),
                '成交城市': cps_deal_date.get('成交城市',None)
            }
    except:
        pass


    # [{"加密手机号":"@LFiHLhmu79ww69c+gzENIDdXnEqJbS6gGUwgt04DpOI=","cps成交日期":"20250822","成交经销商":"湛江市东富汽车销售服务有限公司","成交品牌渠道":"奇瑞汽车","成交品牌":"奇瑞","成交城市":"湛江"}]

    guobu_info_json = row.get('guobu_info', None)
    try:
        guobu_info_list = json.loads(guobu_info_json)
        for guobu_info_date in guobu_info_list:
            date = guobu_info_date.get('国补成交时间',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            date_seq[date]['国补成交'] = {
                '国补品牌渠道': guobu_info_date.get('国补品牌渠道',None),
                '国补车系': guobu_info_date.get('国补车系',None),
            }
    except:
        pass


    # [{"加密手机号":"@LFWPLxWt6N0x6tE+gzENIBiui08mUgbReG4uF1FJJBY=","国补品牌渠道":"一汽红旗","国补车系":"红旗H5","国补成交时间":"20250818"}]

    # 先不加
    # im_dealer_json = row['im_dealer_json']
    # try:
    #     im_dealer_json = json.loads(im_dealer_json)
    #     # print(im_dealer_json)
    #     for im_dealer_date in im_dealer_json:
    #         # print(im_dealer_date)
    #         date = im_dealer_date['date']
    #         if date not in date_seq:
    #             continue
    #         if 'im经销商' not in date_seq[date]:
    #             date_seq[date]['im经销商'] = []
    #         date_seq[date]['im经销商'].append({ 
    #             'IM经销商': im_dealer_date['full_name'],
    #             # '品牌名称': im_dealer_date['品牌名称'],
    #             # 'im经销商数': im_dealer_date['im经销商数']
    #         })
    # except:
    #     pass


    # lbs到店
    '''
    loc_dealer_json = row.get('loc_dealer_name', None) 
    try:
        loc_dealer_json = json.loads(loc_dealer_json)
        for loc_dealer_date in loc_dealer_json:
            date = loc_dealer_date.get('date',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if 'lbs到店' not in date_seq[date]:
                date_seq[date]['lbs到店'] = []
            date_seq[date]['lbs到店'].append({ 
                '经销商名称': loc_dealer_date.get('full_name',None),
                '品牌渠道': loc_dealer_date.get('品牌渠道',None),
            })
    except:
        pass
    '''

    insurance_json = row.get('insurance_list', None)
    try:
        insurance_json = json.loads(insurance_json)
        for insurance_date in insurance_json:
            date = insurance_date.get('上险日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if '交强险' not in date_seq[date]:
                date_seq[date]['交强险'] = []
            date_seq[date]['交强险'].append({
                '上险品牌渠道': insurance_date.get('上险品牌渠道',None)
            })
    except:
        pass

    app_install_json = row.get('app_install_list', None)
    try:
        app_install_json = json.loads(app_install_json)
        for app_install_date in app_install_json:
            date = app_install_date.get('安装日期',None)
            if date is None:
                continue
            date = date.replace('-','')
            if date not in date_seq:
                continue
            if 'app安装' not in date_seq[date]:
                date_seq[date]['app安装'] = []
            date_seq[date]['app安装'].append({
                '安装品牌': app_install_date.get('安装品牌',None)
            })
    except:
        pass


    # IM车系
    im_series_json = row.get('im_series_json', None)
    try:
        im_series_json = json.loads(im_series_json)
        for im_series_date in im_series_json:
            date = im_series_date['日期']
            if date not in date_seq:
                continue
            if 'im会话' not in date_seq[date]:
                date_seq[date]['im会话'] = []
            date_seq[date]['im会话'].append({
                'im会话次数': im_series_date['im会话次数'],
                '车系名称': im_series_date['车系']
            })
    except:
        pass

    
    # [{"车系":"汉L DM","日期":"20250812"},{"车系":"亚洲龙","日期":"20250812"},{"车系":"艾力绅","日期":"20250814"},{"车系":"艾力绅","日期":"20250814"},{"车系":"唐L DM","日期":"20250813"},{"车系":"唐L DM","日期":"20250813"}]
    content_400 = row.get('400_info_json', None)
    try:
        content_400_list = json.loads(content_400)
        for content_400_date in content_400_list:
            date = content_400_date.get('日期',None)
            if date not in date_seq:
                continue
            if date is None:
                continue
            if '电话咨询' not in date_seq[date]:
                date_seq[date]['电话咨询'] = []
            date_seq[date]['电话咨询'].append({
                '车系': content_400_date.get('车系',None)
            })
    except:
        pass

    # print(row.get('用户发文信息', None))
    article = row.get('article', None)
    try:
        article_list = json.loads(article)
        for article_date in article_list:
            date = article_date.get('时间',None)
            if date not in date_seq:
                continue
            if date is None:
                continue
            if '发文' not in date_seq[date]:
                date_seq[date]['发文'] = []
            date_seq[date]['发文'].append({
                '标题': article_date.get('标题',None),
                '车系': article_date.get('车系',None)
            })
    except:
        pass

    # print(row.get('用户评论信息', None))
    comment = row.get('comment', None)
    try:
        comment_list = json.loads(comment)
        for comment_date in comment_list:
            date = comment_date.get('时间',None)
            if date not in date_seq:
                continue
            if date is None:
                continue
            if '评论' not in date_seq[date]:
                date_seq[date]['评论'] = []
            date_seq[date]['评论'].append({
                '内容': comment_date.get('内容',None),
                '文章': comment_date.get('文章',None),
                '车系': comment_date.get('车系',None)
            })
    except:
        pass
        

    clue_series_json = row.get('clue_series_json', None)
    try:
        clue_series_json = json.loads(clue_series_json)
        for clue_series_date in clue_series_json:
            date = clue_series_date.get('留资日期',None)
            if date is None:
                continue
            date = date.replace('-','') 
            if date not in date_seq:
                continue
            if '线索车系' not in date_seq[date]:
                date_seq[date]['线索车系'] = []
            date_seq[date]['线索车系'].append({
                '线索车系': clue_series_date.get('线索车系',None),
                '留资次数': clue_series_date.get('留资次数',None)
            })
    except:
        pass


    # [{"日期":"20260106","车系名称":"凯迪拉克XT5","品牌名称":"上汽通用凯迪拉克","内容标题":"江西二手车卷？老表透明收，透明卖！#凯迪拉克XT5 #江西二手车 #吉安二手车 #江西吉安二手车 #吉安二手车市场","抖音内容阅读数":3,"抖音内容播放时长(秒)":114.649
    dy_content_consume_json = row.get('dy_content_consume', None)
    if dy_content_consume_json is not None:
        try:
            dy_content_consume = json.loads(dy_content_consume_json).get('用户抖音内容消费', None)
        except:
            pass
        # print(dy_content_consume)
    try:
        # dy_content_consume_list = json.loads(dy_content_consume)
        dy_content_consume_list = dy_content_consume
        for dy_content_consume_date in dy_content_consume_list:
            date = dy_content_consume_date.get('日期',None)
            if date is None:
                continue       
            if date not in date_seq:
                continue
            if '抖音内容消费' not in date_seq[date]:
                date_seq[date]['抖音内容消费'] = []
            date_seq[date]['抖音内容消费'].append({
                '车系名称': dy_content_consume_date.get('车系名称',None),
                '品牌名称': dy_content_consume_date.get('品牌名称',None),
                '内容标题': dy_content_consume_date.get('内容标题',None),
                '抖音内容阅读数': dy_content_consume_date.get('抖音内容阅读数',None),
                '抖音内容播放时长(秒)': dy_content_consume_date.get('抖音内容播放时长(秒)',None),
            })
    except:
        pass


    # "用户抖音搜索": [
    # {
    #   "日期": "20260102",
    #   "车系名称": "风云T11",
    #   "品牌名称": "奇瑞汽车",
    #   "搜索次数": 1,
    #   "搜索点击次数": 2,
    #   "搜索停留时长": 451563
    # },
    dy_search_json = row.get('dy_search', None)
    if dy_search_json is not None:
        try:
            dy_search = json.loads(dy_search_json).get('用户抖音搜索', None)
        except:
            pass
    try:
        dy_search_list = dy_search
        for dy_search_date in dy_search_list:
            date = dy_search_date.get('日期',None)
            if date is None:
                continue       
            if date not in date_seq:
                continue
            if '抖音搜索' not in date_seq[date]:
                date_seq[date]['抖音搜索'] = []
            date_seq[date]['抖音搜索'].append({
                '车系名称': dy_search_date.get('车系名称',None),
                '品牌名称': dy_search_date.get('品牌名称',None),
                '搜索次数': dy_search_date.get('搜索次数',None),
                '搜索点击次数': dy_search_date.get('搜索点击次数',None),
                '搜索停留时长': dy_search_date.get('搜索停留时长',None),
            })
    except:
        pass


    # 用户抖音汽车卡片": [
    # {
    #   "日期": "20260104",
    #   "车系名称": "长安X5 PLUS",
    #   "品牌名称": "长安汽车",
    #   "新车卡片曝光数": 1,
    #   "新车卡片点击数": 1,
    # "二手车卡片曝光数": 1
    # },
    dy_feed_card_json = row.get('dy_feed_card', None)
    if dy_feed_card_json is not None:
        try:
            dy_feed_card = json.loads(dy_feed_card_json).get('用户抖音汽车卡片', None)
        except:
            pass
    try:
        dy_feed_card_list = dy_feed_card
        for dy_feed_card_date in dy_feed_card_list:
            date = dy_feed_card_date.get('日期',None)
            if date is None:
                continue       
            if date not in date_seq:
                continue
            if '抖音汽车卡片' not in date_seq[date]:
                date_seq[date]['抖音汽车卡片'] = []
            date_seq[date]['抖音汽车卡片'].append({
                '车系名称': dy_feed_card_date.get('车系名称',None),
                '品牌名称': dy_feed_card_date.get('品牌名称',None),
                '新车卡片曝光数': dy_feed_card_date.get('新车卡片曝光数',None),
                '新车卡片点击数': dy_feed_card_date.get('新车卡片点击数',None),
                '二手车卡片曝光数': dy_feed_card_date.get('二手车卡片曝光数',None),
                '二手车卡片点击数': dy_feed_card_date.get('二手车卡片点击数',None),
            })
    except:
        pass
    
    # [{"到店经销商名称":"吉林通立和众汽车销售服务有限公司","到店车系名称":"上汽大众","到店日期":"2025-12-17"}]
    arrival_info_json = row.get('arrival_info_json', None)
    try:
        arrival_info_list = json.loads(arrival_info_json)
        for arrival_info_date in arrival_info_list:
            date = arrival_info_date.get('到店日期',None)
            if date is None:
                continue    
            date = date.replace('-','')   
            if date not in date_seq:
                continue
            if '到店信息' not in date_seq[date]:
                date_seq[date]['到店信息'] = []
            date_seq[date]['到店信息'].append({
                '车系名称': arrival_info_date.get('到店车系名称',None),
            })
    except:
        pass


#     {
#     "车系名称": "",
#     "购车意愿分": 0.10406235605478287,
#     "车系意愿分": 0.010226672515273094,
#     "融合得分": 0.010226672515273094,
#     "购车意愿": "低购车意愿",
#     "回访日期": "20260117"
#   },

    call_back_leads_json = row.get('call_back_leads_json', None)
    try:
        call_back_leads_list = json.loads(call_back_leads_json)
        for call_back_leads_date in call_back_leads_list:
            date = call_back_leads_date.get('回访日期',None)
            if date is None:
                continue    
            date = date.replace('-','')   
            if date not in date_seq:
                continue
            if '回访信息' not in date_seq[date]:
                date_seq[date]['回访信息'] = []
            date_seq[date]['回访信息'].append({
                # '车系名称': call_back_leads_date.get('车系名称',None),
                # '购车意愿分': call_back_leads_date.get('购车意愿分',None),
                # '车系意愿分': call_back_leads_date.get('车系意愿分',None),
                # '融合得分': call_back_leads_date.get('融合得分',None),
                '购车意愿': call_back_leads_date.get('购车意愿',None),
            })
    except:
        pass

#     {
#     "date": "20251231",
#     "访问车系数": 0,
#     "内容阅读量": 2,
#     "评论量": 0,
#     "点赞量": 0,
#     "分享量": 0,
#     "收藏量": 0,
#     "搜索车系数": 0,
#     "搜索品牌次数": 0,
#     "懂车帝实测访问次数": 0,
#     "排行榜访问次数": 0,
#     "二手车车源浏览量": 0,
#     "二手车内容阅读量": 0,
#     "阅读gid关联车系名称列表": [
#       "途乐",
#       "奥迪Q7"
#     ],
#     "互动gid关联车系名称列表": [],
#     "搜索词列表": [
#       "途乐黑武士"
#     ],
#     "访问车系名称列表": [],
#     "使用参数配置功能车系名称列表": [],
#     "使用差异配置功能车系名称列表": [],
#     "使用车型对比功能车系名称列表": [],
#     "使用车主口碑功能车系名称列表": [],
#     "使用经销商信息功能车系名称列表": [],
#     "使用360看车功能车系名称列表": [],
#     "使用3D看车功能车系名称列表": [],
#     "使用实拍图片功能车系名称列表": [
#       "途乐"
#     ],
#     "使用视频说明书功能车系名称列表": [],
#     "使用资讯功能车系名称列表": [],
#     "二手车页面停留时长，秒": 0,
#     "二手车阅读时长，秒": 0,
#     "内容阅读时长，秒": 39,
#     "访问车系页时长，秒": 0
#   },


    user_behavior_7day_sequence = row.get('user_behavior_7day_sequence', None)
    try:
        user_behavior_7day_sequence_list = json.loads(user_behavior_7day_sequence)
        for user_behavior_7day_sequence_date in user_behavior_7day_sequence_list:
            date = user_behavior_7day_sequence_date.get('date',None)
            if date is None:
                continue    
            date = date.replace('-','')   
            if date not in date_seq:
                continue
            #if '用户行为' not in date_seq[date]:
            #    date_seq[date]['用户行为'] = []
            date_dict = {
                '访问车系数': user_behavior_7day_sequence_date.get('访问车系数',None),
                '内容阅读量': user_behavior_7day_sequence_date.get('内容阅读量',None),
                '评论量': user_behavior_7day_sequence_date.get('评论量',None),
                '点赞量': user_behavior_7day_sequence_date.get('点赞量',None),
                '分享量': user_behavior_7day_sequence_date.get('分享量',None),
                '收藏量': user_behavior_7day_sequence_date.get('收藏量',None),
                '搜索车系数': user_behavior_7day_sequence_date.get('搜索车系数',None),
                '搜索品牌次数': user_behavior_7day_sequence_date.get('搜索品牌次数',None),
                '懂车帝实测访问次数': user_behavior_7day_sequence_date.get('懂车帝实测访问次数',None),
                '排行榜访问次数': user_behavior_7day_sequence_date.get('排行榜访问次数',None),
                '二手车车源浏览量': user_behavior_7day_sequence_date.get('二手车车源浏览量',None),
                '二手车内容阅读量': user_behavior_7day_sequence_date.get('二手车内容阅读量',None),
                '阅读gid关联车系名称列表': user_behavior_7day_sequence_date.get('阅读gid关联车系名称列表',None),
                '互动gid关联车系名称列表': user_behavior_7day_sequence_date.get('互动gid关联车系名称列表',None),
                '搜索词列表': user_behavior_7day_sequence_date.get('搜索词列表',None),
                '访问车系名称列表': user_behavior_7day_sequence_date.get('访问车系名称列表',None),
                '使用参数配置功能车系名称列表': user_behavior_7day_sequence_date.get('使用参数配置功能车系名称列表',None),
                '使用差异配置功能车系名称列表': user_behavior_7day_sequence_date.get('使用差异配置功能车系名称列表',None),
                '使用车型对比功能车系名称列表': user_behavior_7day_sequence_date.get('使用车型对比功能车系名称列表',None),
                '使用车主口碑功能车系名称列表': user_behavior_7day_sequence_date.get('使用车主口碑功能车系名称列表',None),
                '使用经销商信息功能车系名称列表': user_behavior_7day_sequence_date.get('使用经销商信息功能车系名称列表',None),
                '使用360看车功能车系名称列表': user_behavior_7day_sequence_date.get('使用360看车功能车系名称列表',None),
                '使用3D看车功能车系名称列表': user_behavior_7day_sequence_date.get('使用3D看车功能车系名称列表',None),
                '使用实拍图片功能车系名称列表': user_behavior_7day_sequence_date.get('使用实拍图片功能车系名称列表',None),
                '使用视频说明书功能车系名称列表': user_behavior_7day_sequence_date.get('使用视频说明书功能车系名称列表',None),
                '使用资讯功能车系名称列表': user_behavior_7day_sequence_date.get('使用资讯功能车系名称列表',None),
                '二手车页面停留时长，秒': user_behavior_7day_sequence_date.get('二手车页面停留时长，秒',None),
                '二手车阅读时长，秒': user_behavior_7day_sequence_date.get('二手车阅读时长，秒',None),
                '内容阅读时长，秒': user_behavior_7day_sequence_date.get('内容阅读时长，秒',None),
                '访问车系页时长，秒': user_behavior_7day_sequence_date.get('访问车系页时长，秒',None),
            }
            filtered_date_dict = {k: v for k, v in date_dict.items() if (v != 0 and v!=[] and v!=None)}
            date_seq[date]['用户近7app行为'].append(filtered_date_dict)
    except:
        pass


    


    # user_series_info_json = row['user_series_info_json']

    # 统计特征
    stats_30d = row.get('stats_30d', None)
    # print(stats_30d)
    stats_7d = row.get('stats_7d', None)
    stats_1d = row.get('stats_1d', None)
    recent_content_titles_3d = row.get('recent_content_titles_3d', None)
    recent_search_queries_3d = row.get('recent_search_queries_3d', None)


    user_profile_30_json = row.get('user_profile_30_json', None)
    user_profile_90_json = row.get('user_profile_90_json', None)
    user_profile_180_json = row.get('user_profile_180_json', None)


    # 其他非序列特征
    verified_series_json = row.get('verified_series_json', None)


    # 从 label 补充车主认证

    user_base_json = row.get('user_base_info', None)
    ub = {}
    try:
        ub_info = json.loads(user_base_json)
        ub['城市'] = ub_info.get('城市',None)
        ub['激活天数'] = ub_info.get('激活天数',None)
    except:
        pass
    dy_o5a = None#row.get('dy_o5a', None)

    to_del_keys = []
    for key in date_seq:
        if date_seq[key]=={}:
            to_del_keys.append(key)
    for key in to_del_keys:
        date_seq.pop(key)






    #     {
#   "is_intention": 0,
#   "score_intention": 0.6298523106924468,
#   "score_intention_mapping": 62.98523106924468,
#   "is_deal_15d": 1,
#   "score_deal_15d": 0.05662992605714285,
#   "score_deal_15d_mapping": 56,
#   "is_deal_30d": 1,
#   "score_deal_30d": 0.05662992605714285,
#   "score_deal_30d_mapping": 56,
#   "is_deal_60d": 1,
#   "score_deal_60d": 0.05662992605714285,
#   "is_deal_90d": 1,
#   "score_deal_90d": 0.05662992605714285,
#   "is_used_car_intention": 0,
#   "score_used_car_intention": 0.20870311558246613,
#   "score_used_car_intention_mapping": 20,
#   "is_used_car_deal": "0",
#   "score_used_car_deal": 0,
#   "deal_stage": "极高成交意向用户",
#   "series_intention_top1": {
#     "score": 0.0183563195168972,
#     "series_id": 3196
#   },
#   "series_intention_top2": {
#     "score": 0.014396408572793007,
#     "series_id": 3159
#   },
#   "series_intention_top3": {
#     "score": 0.006020867265760899,
#     "series_id": 2971
#   },
#   "sh_series_interest_top1": {
#     "score": 1133.518343914059,
#     "series_id": 3196
#   },
#   "sh_series_interest_top2": {
#     "score": 53.42162547963451,
#     "series_id": 3159
#   },
#   "sh_series_interest_top3": {
#     "score": 33.173789200548754,
#     "series_id": 1462
#   },
#   "used_car_deal_stage": "二手车低意向用户",
#   "sku_price": "150000"
# }


    bh_1_json = row.get('bh_1_json', None)
    bh_1_info = {}
    try:
        bh_1_dict = json.loads(bh_1_json)
        deal_stage = bh_1_dict.get('deal_stage', None)
        

        used_car_deal_stage = bh_1_dict.get('used_car_deal_stage', None)
        series_intention_top1 = bh_1_dict.get('series_intention_top1', None)
        series_intention_top2 = bh_1_dict.get('series_intention_top2', None)
        series_intention_top3 = bh_1_dict.get('series_intention_top3', None)
        bh_1_info['deal_stage'] = deal_stage
        bh_1_info['series_intention_top1'] = series_intention_top1
        bh_1_info['series_intention_top2'] = series_intention_top2
        bh_1_info['series_intention_top3'] = series_intention_top3  
        #bh_1_info［'二手车成交阶段'］ = used_car_deal_stage
        if deal_stage !='极高购车意向用户':
            bh_1_info = {}
    except:
        pass
    

    
    

    return {
        "序列特征": date_seq,
        "其他非序列特征":{
            '车主认证信息': verified_series_json,
            '用户基本信息': ub,
            #'抖音汽车相关o5a': dy_o5a,
            '深度模型&&树模型预测结果': bh_1_info,
        }
    }




def parse_label(row):
    behavior_json_str = row.get('behavior_json', None)
    
    behavior_json = None
    if behavior_json_str is not None and isinstance(behavior_json_str, str):
        try:
            behavior_json = json.loads(behavior_json_str)
        except:
            pass
    
    # 从 behavior_json 中提取字段
    is_deal_7d = None
    is_lead_7d = None
    is_im_7d = None
    is_trade_click_7d = None
    no_conversion_7d = None
    date_diff = -1
    if behavior_json is not None:
        is_deal_7d = behavior_json.get('未来7天是否成交', None) or behavior_json.get('未来30天是否成交', None)
        is_lead_7d = behavior_json.get('未来7天是否留咨', None) or behavior_json.get('未来30天是否留咨', None)
        is_im_7d = behavior_json.get('未来7天是否有im', None) or behavior_json.get('未来30天是否有im', None)
        is_trade_click_7d = behavior_json.get('未来7天是否有交易属性行为点击', None) or behavior_json.get('未来30天是否有交易属性行为点击', None)
        no_conversion_7d = behavior_json.get('无转化和交易行为', None)
        liuzi_date_diff = behavior_json.get('未来7天留资时间差', -1) if behavior_json.get('未来7天留资时间差') is not None else behavior_json.get('未来30天留资时间差', -1)
        im_date_diff = behavior_json.get('未来7天im时间差', -1) if behavior_json.get('未来7天im时间差') is not None else behavior_json.get('未来30天im时间差', -1)
        click_date_diff = behavior_json.get('未来7天点击时间差', -1) if behavior_json.get('未来7天点击时间差') is not None else behavior_json.get('未来30天点击时间差', -1)
        im_click_date_diff = behavior_json.get('未来7天im+点击时间差', -1) if behavior_json.get('未来7天im+点击时间差') is not None else behavior_json.get('未来30天im+点击时间差', -1)
        
        # 取四个变量中大于零的最小值
        positive_values = [x for x in [liuzi_date_diff, im_date_diff, click_date_diff, im_click_date_diff] if x >= 0]
        date_diff = min(positive_values) if positive_values else -1
    # 判定标签等级
    intention_level = '低'
    if is_deal_7d == '是' or is_lead_7d == '是' or is_im_7d == '是':
        intention_level = '高'
    elif no_conversion_7d == '是' or is_trade_click_7d == '是':
        intention_level = '低'
    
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


# ==========================================
def get_date_list_str(mid_date_str, before_range, after_range):
    """根据基准日期生成时间窗口列表"""
    mid_date = datetime.datetime.strptime(mid_date_str, '%Y%m%d')
    start_date = mid_date - datetime.timedelta(days=before_range)
    date_list = [start_date + datetime.timedelta(days=i) for i in range(before_range + after_range + 1)]
    return [date.strftime('%Y%m%d') for date in date_list]


# ==========================================
# 2. 数据加载与预处理模块
# ==========================================
def load_and_preprocess_data(config):
    """轻量化版本：读取CSV，所有列均作为输入特征"""
    print(f"📂 开始加载数据: {config.DATA_PATH}")
    date_list_str = get_date_list_str(config.CURRENT_DATE, config.BEFORE_DATE_RANGE, config.AFTER_DATE_RANGE)
    # 支持读取 CSV 文件
    try:
        final_df = pd.read_csv(config.DATA_PATH)
    except Exception as e:
        print(f"读取 CSV 失败，尝试读取 Excel: {e}")
        try:
            final_df = pd.read_excel(config.DATA_PATH)
        except Exception as e2:
            print(f"读取 Excel 失败，尝试读取 TXT (\t 分隔): {e2}")
            # 定义表头
            headers = [
                'device_id', 'dy_did', 'natureperson_id', 'dy_natureperson_id',
                'full_event_list', 'message_info_list', 'scene_stats_list', 'verified_series_json',
                'user_base_info', 'clue_list', 'app_c2_clue_json', 'dy_c2_clue_json',
                'app_c1_clue_json', 'app_c2_deal_json', 'cps_deal_info', 'guobu_info',
                'im_dealer_name', '400_info_json', 'loc_dealer_name', 'insurance_list',
                'app_install_list', 'im_series_json', 'clue_series_json', 'user_series_info_json',
                'dy_o5a', 'dy_content_consume', 'dy_feiyu_clue', 'dy_search',
                'dy_feed_card', 'stats_30d', 'stats_7d', 'stats_1d',
                'recent_content_titles_3d', 'recent_search_queries_3d', 'action_filtered_json', 'arrival_info_json',
                'call_back_leads_json', 'dcc_call_json', 'user_profile_30_json', 'user_profile_90_json',
                'user_profile_180_json', 'user_behavior_7day_sequence', 'article', 'comment',
                'bh_1_json', 'behavior_json', 'is_new_car_deal', 'is_used_car_deal',
                'is_lead', 'sample_type', 'label_source', 'is_train',
                'is_car_owner', 'car_owner_deal_list', 'last_active_date', 'date', 'version'
            ]
            final_df = pd.read_csv(config.DATA_PATH, sep='\t', names=headers, encoding='utf-8')
    print(f"📊 总样本: {len(final_df)}")
    '''
    # 过滤device_id不等于69846799504的样本
    target_device_id = 7510790023022167611#142270303608940#64250181858026
    # 检查device_id列是否存在
    if 'device_id' in final_df.columns:
        final_df = final_df[final_df['device_id'] == target_device_id]
    elif '用户设备 id' in final_df.columns:
        final_df = final_df[final_df['用户设备 id'] == target_device_id]
    else:
        print("⚠️  未找到device_id列，无法过滤")
    '''
    print(f"📊 过滤后样本: {len(final_df)}")
    
    # 随机打乱数据顺序
    import random
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    print("🔀 数据已随机打乱")
    
    data_seq_all = []
    
    for idx, row in tqdm.tqdm(final_df.iterrows(), total=len(final_df), desc="特征解析与抽取"):
        
        # 提取指定的关键字段，如果不存在则赋默认值
        device_id = row.get('用户设备 id', row.get('device_id', f"unknown_{idx}"))
        bh_1_json_str = row.get('buyerhunter 打分信息', row.get('bh_1_json', '{}'))
        
        bh_1_json = {}
        try:
            if pd.notna(bh_1_json_str) and isinstance(bh_1_json_str, str):
                bh_1_json = json.loads(bh_1_json_str)
        except:
            pass
        parsed_input = parse_event_to_time_seq(date_list_str, row)
        
        # Label 强行设定为 positive
        parsed_label = parse_label(row)
        
        data_seq_all.append({
            'device_id': device_id,
            'input': parsed_input,
            'label': parsed_label,
            'bh_1_json': bh_1_json
        })
        
    return data_seq_all


# ==========================================
# 3. 异步 API 调用与保存模块
# ==========================================
async def call_api_async(session, item, model_name, api_url, headers, semaphore, output_file, pbar, timeout):
    """异步单次API调用"""
    async with semaphore:
        start_time = time.time()
        
        # 准备请求数据
        payload = {
            "model": model_name,
            "messages": item['messages'],
            "temperature": 0.0,
            "max_tokens": Config.MAX_TOKENS,
            "thinking": {"type": "enabled"}
        }
        
        try:
            # 发送请求
            async with session.post(api_url, headers=headers, json=payload, timeout=timeout) as response:
                if response.status != 200:
                    error_text = await response.text()
                    print(f"\nAPI请求失败 (HTTP {response.status}): {error_text}")
                    pbar.update(1)
                    return False
                    
                result = await response.json()
                end_time = time.time()
                time_cost = end_time - start_time
                
                # 提取回复内容
                generated_text = result['choices'][0]['message']['content']
                think = result['choices'][0]['message'].get('reasoning_content', None)
                
                # 构建写入结果
                write_json = {
                    'device_id': item['device_id'],
                    'label': item['label'],
                    'bh_1_json': item['bh_1_json'],
                    'time_cost': time_cost,
                    'messages': item['messages'],
                    'think': think,
                    'response': generated_text
                }
                
                # 写入文件
                output_file.write(json.dumps(write_json, ensure_ascii=False) + '\n')
                output_file.flush()
                
                pbar.update(1)
                return True
                
        except Exception as e:
            print(f"\nAPI调用异常: device_id={item['device_id']}")
            traceback.print_exc()
            pbar.update(1)
            return False

async def call_api_async_128(session, item, api_url, headers, semaphore, output_file, pbar, timeout):
    """异步单次API调用（128b网关）"""
    async with semaphore:
        start_time = time.time()

        payload = {
            "model": Config.MODEL_NAME_128,
            "messages": item["messages"],
            "temperature": 0.6,
            "max_tokens": Config.MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": True},
        }

        try:
            async with session.post(api_url, headers=headers, json=payload, timeout=timeout) as response:
                if response.status != 200:
                    error_text = await response.text()
                    print(f"\nAPI请求失败 (HTTP {response.status}): {error_text}")
                    pbar.update(1)
                    return False

                result = await response.json()
                end_time = time.time()
                time_cost = end_time - start_time

                generated_text = result["choices"][0]["message"]["content"]
                think = result["choices"][0]["message"].get("reasoning_content", None)

                write_json = {
                    "device_id": item["device_id"],
                    "label": item["label"],
                    "bh_1_json": item["bh_1_json"],
                    "time_cost": time_cost,
                    "messages": item["messages"],
                    "think": think,
                    "response": generated_text,
                }

                output_file.write(json.dumps(write_json, ensure_ascii=False) + "\n")
                output_file.flush()

                pbar.update(1)
                return True

        except Exception:
            print(f"\nAPI调用异常: device_id={item['device_id']}")
            traceback.print_exc()
            pbar.update(1)
            return False


async def call_api_async_deepseekv4(session, item, api_url, headers, semaphore, output_file, pbar, timeout):
    """异步单次API调用（deepseekv4网关）"""
    async with semaphore:
        start_time = time.time()

        payload = {
            "model": Config.MODEL_NAME_DEEPSEEKV4,
            "messages": item["messages"],
            "temperature": 0.6,
            "max_tokens": Config.MAX_TOKENS,
        }

        try:
            async with session.post(api_url, headers=headers, json=payload, timeout=timeout) as response:
                if response.status != 200:
                    error_text = await response.text()
                    print(f"\nAPI请求失败 (HTTP {response.status}): {error_text}")
                    pbar.update(1)
                    return False

                result = await response.json()
                end_time = time.time()
                time_cost = end_time - start_time

                generated_text = result["choices"][0]["message"]["content"]
                think = result["choices"][0]["message"].get("reasoning_content", None)

                write_json = {
                    "device_id": item["device_id"],
                    "label": item["label"],
                    "bh_1_json": item["bh_1_json"],
                    "time_cost": time_cost,
                    "messages": item["messages"],
                    "think": think,
                    "response": generated_text,
                }

                output_file.write(json.dumps(write_json, ensure_ascii=False) + "\n")
                output_file.flush()

                pbar.update(1)
                return True

        except Exception:
            print(f"\nAPI调用异常: device_id={item['device_id']}")
            traceback.print_exc()
            pbar.update(1)
            return False


async def call_api_async_gemini(session, item, model_name, api_key, api_base, semaphore, output_file, pbar, timeout):
    """异步单次API调用（Gemini模型）"""
    async with semaphore:
        start_time = time.time()
        
        # 创建唯一的logid
        log_id = str(uuid.uuid4())
        
        # 创建AzureOpenAI客户端
        client = openai.AzureOpenAI(
            api_key=api_key,
            azure_endpoint=api_base,
            api_version="2024-03-01-preview",
        )
        
        try:
            # 发送请求
            response = client.chat.completions.create(
                model=model_name,
                messages=item['messages'],
                stream=False,
                max_tokens=Config.MAX_TOKENS,
                temperature=0.0,
                extra_headers={"X-TT-LOGID": log_id},
                extra_body={
                    "thinking": {
                        "include_thoughts": True,
                        "budget_tokens": 2000
                    }
                }
            )
            
            end_time = time.time()
            time_cost = end_time - start_time
            
            # 提取回复内容
            generated_text = response.choices[0].message.content
            # 尝试提取thinking内容（Gemini的thinking格式可能不同）
            think = None
            if hasattr(response.choices[0].message, 'reasoning'):
                think = response.choices[0].message.reasoning
            elif hasattr(response, 'thinking'):
                think = response.thinking
            
            # 构建写入结果
            write_json = {
                'device_id': item['device_id'],
                'label': item['label'],
                'bh_1_json': item['bh_1_json'],
                'time_cost': time_cost,
                'messages': item['messages'],
                'think': think,
                'response': generated_text
            }
            
            # 写入文件
            output_file.write(json.dumps(write_json, ensure_ascii=False) + '\n')
            output_file.flush()
            
            pbar.update(1)
            return True
            
        except Exception as e:
            print(f"\nGemini API调用异常: device_id={item['device_id']}")
            traceback.print_exc()
            pbar.update(1)
            return False


def parse_azure_responses_response(response):
    """
    解析Azure OpenAI responses API的响应，提取最终答案和思考过程
    
    响应结构分析：
    - output[0] 通常是 reasoning（思考过程），但可能 content 为空
    - output[1] 通常是 message（最终回复）
    - reasoning 字段是配置参数，不是实际思考内容
    """
    result = {
        "final_answer": None,
        "reasoning": None,
        "log_id": response._request_id if hasattr(response, '_request_id') else None,
        "has_reasoning_tokens": False
    }
    
    try:
        response_dict = response.model_dump()
        
        # 检查是否使用了 reasoning tokens（说明有思考过程）
        if "usage" in response_dict:
            output_details = response_dict["usage"].get("output_tokens_details", {})
            if output_details.get("reasoning_tokens", 0) > 0:
                result["has_reasoning_tokens"] = True
        
        # 提取输出内容
        if "output" in response_dict:
            output = response_dict["output"]
            if isinstance(output, list):
                for item in output:
                    if isinstance(item, dict):
                        item_type = item.get("type")
                        
                        # 1. 提取思考过程（type: reasoning）
                        if item_type == "reasoning" and result["reasoning"] is None:
                            # 尝试从 content 提取
                            if "content" in item and item["content"]:
                                if isinstance(item["content"], list):
                                    reasoning_texts = []
                                    for content_item in item["content"]:
                                        if isinstance(content_item, dict) and content_item.get("type") == "text":
                                            reasoning_texts.append(content_item.get("text", ""))
                                    result["reasoning"] = "\n".join(reasoning_texts)
                            
                            # 尝试从 summary 提取
                            if result["reasoning"] is None and "summary" in item and item["summary"]:
                                if isinstance(item["summary"], list):
                                    summary_texts = []
                                    for summary_item in item["summary"]:
                                        if isinstance(summary_item, dict):
                                            if "text" in summary_item:
                                                summary_texts.append(summary_item["text"])
                                            elif "content" in summary_item:
                                                for sub in summary_item["content"]:
                                                    if isinstance(sub, dict) and sub.get("type") == "text":
                                                        summary_texts.append(sub.get("text", ""))
                                    result["reasoning"] = "\n".join(summary_texts)
                        
                        # 2. 提取最终答案（type: message, role: assistant）
                        elif item_type == "message" and item.get("role") == "assistant" and result["final_answer"] is None:
                            if "content" in item and isinstance(item["content"], list):
                                for content in item["content"]:
                                    if isinstance(content, dict) and content.get("type") == "output_text":
                                        result["final_answer"] = content.get("text")
                                        break
        
        # 特殊处理：如果 reasoning tokens 被使用但内容为空
        if result["has_reasoning_tokens"] and result["reasoning"] is None:
            result["reasoning"] = "[思考过程已生成但未返回，请检查API配置]"
        
    except Exception as e:
        print(f"⚠️  解析失败: {e}")
    
    return result


async def call_api_async_gpt(session, item, model_name, api_key, api_base, semaphore, output_file, pbar, timeout):
    """异步单次API调用（GPT模型）"""
    async with semaphore:
        start_time = time.time()
        
        # 创建唯一的logid
        log_id = str(uuid.uuid4())
        
        # 创建AzureOpenAI客户端
        client = openai.AzureOpenAI(
            api_key=api_key,
            api_version="2024-03-01-preview",
            azure_endpoint=api_base
        )
        
        try:
            # 发送请求，使用responses API并启用reasoning模式
            response = client.responses.create(
                model=model_name,
                input=item['messages'],
                extra_headers={
                    "X-TT-LOGID": log_id
                },
                reasoning={"effort": "high", "summary": "detailed"},
                max_output_tokens=8000,
            )
            
            end_time = time.time()
            time_cost = end_time - start_time
            
            # 使用解析函数提取结果
            parsed = parse_azure_responses_response(response)
            generated_text = parsed["final_answer"]
            think = parsed["reasoning"]
            
            # 如果解析失败，尝试从原始响应中提取
            if generated_text is None:
                # 降级处理：尝试从响应的其他位置提取
                try:
                    if hasattr(response, 'output') and response.output:
                        for output_item in response.output:
                            if hasattr(output_item, 'type') and output_item.type == "message":
                                if hasattr(output_item, 'content') and output_item.content:
                                    for content in output_item.content:
                                        if hasattr(content, 'type') and content.type == "output_text":
                                            generated_text = content.text
                                            break
                except:
                    pass
            
            # 构建写入结果
            write_json = {
                'device_id': item['device_id'],
                'label': item['label'],
                'bh_1_json': item['bh_1_json'],
                'time_cost': time_cost,
                'messages': item['messages'],
                'think': think,
                'response': generated_text
            }
            
            # 写入文件
            output_file.write(json.dumps(write_json, ensure_ascii=False) + '\n')
            output_file.flush()
            
            pbar.update(1)
            return True
            
        except Exception as e:
            print(f"\nGPT API调用异常: device_id={item['device_id']}")
            traceback.print_exc()
            pbar.update(1)
            return False


async def batch_inference_async(batch_data, config, output_file, version):
    """异步批量推理"""
    if version == "qwen":
        # qwen模型推理（同步）
        llm, tokenizer = load_qwen_model(config)
        success_count = run_qwen_model(batch_data, config, output_file, llm, tokenizer)
        return success_count
    elif version == "128":
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer <API KEY>",
        }
        api_url = config.API_URL_128
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async_128(
            session, item, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "397":
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer <API KEY>",
        }
        api_url = config.API_URL_397
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async(
            session, item, config.MODEL_NAME_397, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "deepseek":
        headers = {
            "Authorization": f"Bearer {config.API_KEY_DEEPSEEK}",
            "Content-Type": "application/json",
        }
        api_url = f"{config.API_BASE_URL}/chat/completions"
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async(
            session, item, config.MODEL_NAME_DEEPSEEK, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "deepseekv4":
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.API_KEY_DEEPSEEKV4}",
        }
        api_url = config.API_URL_DEEPSEEKV4
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async_deepseekv4(
            session, item, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "glm":
        headers = {
            "Authorization": f"Bearer {config.API_KEY_GLM}",
            "Content-Type": "application/json",
        }
        api_url = f"{config.API_BASE_URL}/chat/completions"
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async(
            session, item, config.MODEL_NAME_GLM, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "gemini":
        # Gemini模型使用openai SDK调用
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async_gemini(
            session, item, config.MODEL_NAME_GEMINI, config.API_KEY_GEMINI, config.GEMINI_API_BASE, 
            semaphore, output_file, pbar, config.TIMEOUT
        )
    elif version == "gpt":
        # GPT模型使用openai SDK调用
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async_gpt(
            session, item, config.MODEL_NAME_GPT, config.API_KEY_GPT, config.GPT_API_BASE, 
            semaphore, output_file, pbar, config.TIMEOUT
        )
    else:
        headers = {
            "Authorization": f"Bearer {config.API_KEY}",
            "Content-Type": "application/json",
        }
        api_url = f"{config.API_BASE_URL}/chat/completions"
        task_factory = lambda session, item, semaphore, output_file, pbar: call_api_async(
            session, item, config.MODEL_NAME, api_url, headers, semaphore, output_file, pbar, config.TIMEOUT
        )

    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT)
    pbar = tqdm.tqdm(total=len(batch_data), desc="异步API推理")
    
    async with aiohttp.ClientSession() as session:
        tasks = [
            task_factory(session, item, semaphore, output_file, pbar)
            for item in batch_data
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    
    pbar.close()
    return sum(1 for r in results if r is True)


# ==========================================
# 4. 提示词与长度计算模块
# ==========================================
# ==========================================
# 4. 提示词与长度计算模块
# ==========================================
def get_system_prompt(date_now):
    # 动态获取当前脚本所在目录，拼出 prompt 文件的绝对路径
    prompt_path = os.path.join(os.path.dirname(__file__), 'prompt', 'system_prompt_3stage_noprob.md')#'system_prompt_2label_xw_fix1_nodesc_add_chain_explain_miss_nostat_reflect_liuzi_thought_lite_dy_dcd_score_cot_7day_class4.md')
    
    # 读取 markdown 模板文件
    with open(prompt_path, 'r', encoding='utf-8') as f:
        prompt_template = f.read()
    
    # 替换占位符并返回最终 prompt
    return prompt_template.replace('{date_now}', date_now)

def load_qwen_model(config):
    """加载qwen模型"""
    print(f"加载qwen模型: {config.QWEN_MODEL_PATH}")
    llm = LLM(model=config.QWEN_MODEL_PATH, dtype='float16', tensor_parallel_size=1)
    tokenizer = AutoTokenizer.from_pretrained(config.QWEN_MODEL_PATH, fix_mistral_regex=True)
    return llm, tokenizer

def run_qwen_model(batch_data, config, output_file, llm, tokenizer):
    """使用qwen模型进行批量推理"""
    sampling_params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=8192)
    batch_size = getattr(config, 'BATCH_SIZE', 16)  # 默认batch size为16
    max_model_len = getattr(config, 'MAX_MODEL_LEN', 40960)  # 模型最大长度
    
    total_batches = (len(batch_data) + batch_size - 1) // batch_size
    print(f"\n⚡ 开始qwen模型批量推理 | 总样本: {len(batch_data)} | Batch Size: {batch_size} | 总批次: {total_batches}")
    
    pbar = tqdm.tqdm(total=len(batch_data), desc="qwen模型推理")
    
    for batch_idx in range(0, len(batch_data), batch_size):
        current_batch = batch_data[batch_idx:batch_idx + batch_size]
        
        try:
            start_time = time.time()
            # 准备batch prompts，过滤掉过长的样本
            batch_prompts = []
            valid_items = []
            
            for item in current_batch:
                messages = item['messages']
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                # 计算prompt的token长度
                prompt_tokens = tokenizer(prompt, return_tensors='pt')['input_ids'].shape[1]
                
                if prompt_tokens > max_model_len:
                    print(f"警告: 样本 {item['device_id']} 的长度 ({prompt_tokens} tokens) 超过模型最大长度 ({max_model_len} tokens)，跳过该样本")
                    # 为跳过的样本生成一个错误结果
                    result = {
                        'device_id': item['device_id'],
                        'label': item['label'],
                        'bh_1_json': item['bh_1_json'],
                        'time_cost': 0.0,
                        'messages': item['messages'],
                        'think': None,
                        'response': f"错误: 输入长度超过模型最大限制 ({prompt_tokens} > {max_model_len})"
                    }
                    output_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output_file.flush()
                    pbar.update(1)
                else:
                    batch_prompts.append(prompt)
                    valid_items.append(item)
            
            # 如果没有有效样本，跳过该批次
            if not valid_items:
                continue
            
            # 批量推理
            outputs = llm.generate(batch_prompts, sampling_params=sampling_params)
            batch_time = time.time() - start_time
            
            # 处理每个样本的输出
            for i, (item, output) in enumerate(zip(valid_items, outputs)):
                generated_text = output.outputs[0].text
                time_cost = batch_time / len(valid_items)  # 平均时间
                
                # 提取think字段（Qwen模型的推理内容）
                think = getattr(output.outputs[0], 'reasoning', None)
                
                # 保存结果
                result = {
                    'device_id': item['device_id'],
                    'label': item['label'],
                    'bh_1_json': item['bh_1_json'],
                    'time_cost': time_cost,
                    'messages': item['messages'],
                    'think': think,
                    'response': generated_text
                }
                
                # 直接使用传入的output_file对象
                output_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                output_file.flush()
                pbar.update(1)
                
        except Exception as e:
            print(f"推理失败: {str(e)}")
            # 即使出错也要更新进度条
            for _ in current_batch:
                pbar.update(1)
    
    pbar.close()
    return len(batch_data)

def prepare_prompts(data_seq_all, config):
    """构造完整的对话 Messages 并根据长度排序以优化 Batch"""
    system_prompt = get_system_prompt(config.CURRENT_DATE)
    batch_data_with_lengths = []
    
    # 尝试加载 tokenizer 仅用于长度计算，如果失败则粗略估计
    try:
        tokenizer = AutoTokenizer.from_pretrained('/mnt/bn/user-understanding-hl/models/Qwen3-8B', fix_mistral_regex=True)
    except:
        tokenizer = None
    
    for d in tqdm.tqdm(data_seq_all, desc="构建Messages"):
        user_content = f"用户的历史行为信息：\n{str(d['input'])}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        if tokenizer:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompt_length = len(tokenizer.encode(prompt))
        else:
            prompt_length = len(str(messages)) # 粗略估计
        
        batch_data_with_lengths.append({
            'device_id': d['device_id'],
            'label': d['label'],
            'bh_1_json': d['bh_1_json'],
            'messages': messages,
            'prompt_length': prompt_length
        })
        
    # 按长度排序
    batch_data_with_lengths.sort(key=lambda x: x['prompt_length'])
    return batch_data_with_lengths


# ==========================================
# 5. 主函数入口
# ==========================================
async def main_async(args):
    print("="*60)
    print("        用户购车意向预测 - 豆包异步API推理")
    print("="*60)
    print(f"\n配置参数:")
    print(f"  - 输入数据: {Config.DATA_PATH}")
    print(f"  - 输出文件: {Config.get_output_file(args.version)}")
    if args.version == "128":
        print(f"  - 模型: {Config.MODEL_NAME_128}")
        print(f"  - API版本: 128")
    elif args.version == "397":
        print(f"  - 模型: {Config.MODEL_NAME_397}")
        print(f"  - API版本: 397")
    elif args.version == "qwen":
        print(f"  - 模型: {Config.QWEN_MODEL_NAME}")
        print(f"  - API版本: qwen")
    elif args.version == "deepseek":
        print(f"  - 模型: {Config.MODEL_NAME_DEEPSEEK}")
        print(f"  - API版本: deepseek")
    elif args.version == "deepseekv4":
        print(f"  - 模型: {Config.MODEL_NAME_DEEPSEEKV4}")
        print(f"  - API版本: deepseekv4")
    elif args.version == "glm":
        print(f"  - 模型: {Config.MODEL_NAME_GLM}")
        print(f"  - API版本: glm")
    elif args.version == "gemini":
        print(f"  - 模型: {Config.MODEL_NAME_GEMINI}")
        print(f"  - API版本: gemini")
    elif args.version == "gpt":
        print(f"  - 模型: {Config.MODEL_NAME_GPT}")
        print(f"  - API版本: gpt")
    else:
        print(f"  - 模型: {Config.MODEL_NAME}")
        print(f"  - API版本: ori")
    print(f"  - 并发数: {Config.MAX_CONCURRENT}")
    print(f"  - 超时: {Config.TIMEOUT}秒")
    print("="*60)
    
    # 1. 加载并预处理数据
    data_seq_all = load_and_preprocess_data(Config)
    
    # ===== 截断逻辑 =====
    if args.num_samples is not None:
        print(f"\n⚠️  [测试模式] 已指定 --num_samples {args.num_samples}，仅截取前 {args.num_samples} 条数据进行推理！")
        data_seq_all = data_seq_all[:args.num_samples]
    else:
        print(f"\n🚀  [全量模式] 未指定限制，将跑全量 {len(data_seq_all)} 条数据！")
    # ==========================
    
    # 2. 构造 Prompt
    batch_data = prepare_prompts(data_seq_all, Config)
    
    # 打乱顺序（API并发模式下，打乱顺序有助于请求负载均衡）
    import random
    random.shuffle(batch_data)
    
    # 3. 异步批量推理
    output_file_path = Config.get_output_file(args.version)
    
    # 检查输出文件是否已存在，处理漏掉的数据
    processed_device_ids = set()
    if os.path.exists(output_file_path):
        print(f"\n⚠️  输出文件已存在，检查已处理的数据...")
        try:
            with open(output_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        device_id = obj.get('device_id')
                        if device_id:
                            processed_device_ids.add(device_id)
                    except Exception:
                        pass
            print(f"✅ 已找到 {len(processed_device_ids)} 个已处理的样本")
            
            # 过滤掉已处理的样本
            original_count = len(batch_data)
            batch_data = [item for item in batch_data if item['device_id'] not in processed_device_ids]
            filtered_count = len(batch_data)
            print(f"📊 过滤后剩余 {filtered_count} 个样本需要处理")
            
            if filtered_count == 0:
                print("🎉 所有样本已处理完成，无需继续")
                return
        except Exception as e:
            print(f"⚠️  读取输出文件失败: {e}")
            print("将重新处理所有样本")
    
    print(f"\n⚡ 开始异步API推理 | 总样本: {len(batch_data)} | 并发: {Config.MAX_CONCURRENT}")
    
    start_time = time.time()
    # 如果文件已存在，使用追加模式
    mode = 'a' if os.path.exists(output_file_path) else 'w'
    with open(output_file_path, mode, encoding='utf-8') as output_file:
        success_count = await batch_inference_async(batch_data, Config, output_file, args.version)
    
    end_time = time.time()
    print(f"\n✅ 推理完成！总耗时: {end_time - start_time:.2f}秒")
    print(f"成功处理: {success_count}/{len(batch_data)}")
    print(f"结果已实时保存到: {output_file_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="豆包 API 批量推理脚本")
    parser.add_argument('--num_samples', type=int, default=None, help='指定测试的样本数量。不填则跑全量数据。')
    parser.add_argument("--version", type=str, default="doubao", choices=["doubao", "128", "397", "qwen", "deepseek", "deepseekv4", "glm", "gemini", "gpt"], help="选择API调用方式：doubao、128、397、qwen、deepseek、deepseekv4、glm、gemini 或 gpt")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))