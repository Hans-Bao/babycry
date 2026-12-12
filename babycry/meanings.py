"""哭声类别 → 含义与照护建议。

类别沿用公开数据集 Donate-a-Cry（参考 Dunstan Baby Language 分类）：
hungry / burping / belly_pain / discomfort / tired。
"""
from __future__ import annotations

MEANINGS: dict[str, dict] = {
    "hungry": {
        "title": "饿了",
        "group": "生理需求",
        "description": "节律性、反复的哭声，常伴随咂嘴、找奶、吸吮手指。",
        "advice": ["检查距上次喂奶的时间", "观察是否有觅食反射（转头、张嘴）", "尝试喂奶"],
    },
    "burping": {
        "title": "胀气，需要拍嗝",
        "group": "胀气 / 拍嗝",
        "description": "吃奶后不久出现的短促、断续的哭闹，身体扭动。",
        "advice": ["竖抱宝宝，头靠肩膀", "空心掌由下往上轻拍背部", "喂奶中途和喂完后各拍一次"],
    },
    "belly_pain": {
        "title": "肚子不舒服（可能胀气/肠绞痛）",
        "group": "身体不舒服",
        "description": "尖锐、高音调、持续的哭声，常蹬腿、蜷腿。",
        "advice": ["顺时针轻揉腹部", "做蹬自行车式的被动腿部运动", "飞机抱（趴在前臂上）",
                   "如伴随发热、呕吐、便血或持续哭闹超过 3 小时，请及时就医"],
    },
    "discomfort": {
        "title": "不舒服，需要安抚",
        "group": "需要安抚",
        "description": "烦躁、哼唧式哭闹，可能是太冷/太热、衣物或姿势不舒服。",
        "advice": ["摸后颈判断冷热，调整衣物", "调整抱姿或换个环境", "抱起来轻摇、轻声安抚"],
    },
    "diaper": {
        "title": "尿布湿了/脏了，需要换尿布",
        "group": "生理需求",
        "description": "排尿或排便后的不适哭闹，常在睡醒、喂奶后出现，换完尿布后通常能很快平静。",
        "advice": ["检查并更换尿布", "清洁后让小屁屁晾干，必要时涂护臀膏", "如出现红屁股持续不退或破皮，咨询医生"],
    },
    "tired": {
        "title": "困了，需要哄睡",
        "group": "需要安抚",
        "description": "伴随打哈欠、揉眼睛的低强度、带鼻音的哭闹。",
        "advice": ["减少光线和噪音", "襁褓包裹或白噪音", "轻拍、摇晃哄睡"],
    },
}

LABELS = list(MEANINGS)

# 只出现在家长反馈里、不会作为"原因"预测的标签（与 BabyLens quicklog 词表一致）：
# other = 其他原因；not_crying = 其实没在哭（检测误报，可用于改进检测模型）
FEEDBACK_ONLY_LABELS = ["other", "not_crying"]
FEEDBACK_LABELS = LABELS + FEEDBACK_ONLY_LABELS

# 数据集文件名中的缩写
CODE_TO_LABEL = {"hu": "hungry", "bu": "burping", "bp": "belly_pain", "dc": "discomfort", "ti": "tired",
                 "ch": "discomfort"}  # cold/hot，清洗版已并入 discomfort

DISCLAIMER = ("识别结果仅供参考，基于公开数据训练、准确率有限，不能替代对宝宝的观察和医生的判断。"
              "如宝宝发热、精神差、呼吸异常或持续哭闹无法安抚，请及时就医。")


def describe(label: str) -> dict:
    if label not in MEANINGS:
        raise KeyError(f"未知类别: {label}")
    return {"label": label, **MEANINGS[label]}
