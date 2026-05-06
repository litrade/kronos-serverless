import runpod
import pandas as pd
from model import Kronos, KronosTokenizer, KronosPredictor

# 启动时自动加载模型（第一次会下载，之后缓存）
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")  # 可改成 base 或 large
predictor = KronosPredictor(model, tokenizer, max_context=512)

def handler(job):
    input_data = job["input"]
    # 输入格式示例：{"df": [{"open":100, "high":102, ...}], "pred_len": 10, "lookback": 400}
    df_dict = input_data.get("df", [])
    pred_len = input_data.get("pred_len", 10)
    lookback = input_data.get("lookback", 400)
    
    df = pd.DataFrame(df_dict)
    if 'timestamps' in df.columns:
        df['timestamps'] = pd.to_datetime(df['timestamps'])
    
    # 取历史数据
    x_df = df[['open', 'high', 'low', 'close', 'volume', 'amount']].iloc[:lookback]
    x_timestamp = df['timestamps'].iloc[:lookback]
    
    # 未来时间戳
    last_time = x_timestamp.iloc[-1]
    y_timestamp = pd.date_range(start=last_time, periods=pred_len+1, freq='D')[1:]
    
    # 预测
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=0.8,          # 可调节参数
        top_p=0.9,
        sample_count=1
    )
    
    return {
        "status": "success",
        "prediction": pred_df.to_dict("records")
    }

runpod.serverless.start({"handler": handler})
