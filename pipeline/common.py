# -*- coding: utf-8 -*-
"""项目公共配置：学历、专业、技能词典与示例岗位模板。

所有路径都相对于本文件所在项目根目录，不依赖当前工作目录。
"""
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
MODEL_DIR = BASE_DIR / "models"
SAMPLE_DIR = BASE_DIR / "sample_resumes"
DB_PATH = DATA_DIR / "app.db"

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
MAX_CONTENT_LENGTH = 10 * 1024 * 1024
MAX_FILES_PER_UPLOAD = 20

# 学历层次：数值越大越高
EDU_RANK = {
    "博士": 4,
    "硕士": 3,
    "本科": 2,
    "大专": 1,
    "高中": 0,
}
EDU_ORDER = ["博士", "硕士", "本科", "大专", "高中"]
EDU_ALIASES = {
    "博士": ["博士", "博士研究生", "phd", "ph.d"],
    "硕士": ["硕士", "硕士研究生", "研究生", "master", "mba"],
    "本科": ["本科", "学士", "大学本科", "bachelor"],
    "大专": ["大专", "专科", "高职", "专科生"],
    "高中": ["高中", "中专", "中职", "技校"],
}

# 少量用于示例数据的专业词表
MAJOR_KEYWORDS = [
    "计算机科学与技术", "软件工程", "人工智能", "数据科学与大数据技术",
    "统计学", "应用统计学", "数学与应用数学", "信息与计算科学",
    "电子信息工程", "通信工程", "自动化", "信息管理与信息系统",
    "网络工程", "信息安全", "物联网工程", "电子商务",
    "会计学", "市场营销", "汉语言文学", "机械工程", "英语", "工商管理",
]

# 技能词典：规范技能名 -> 识别别名（英文按词边界匹配，中文按子串匹配）
SKILLS = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "Go": ["golang", "go语言", "go"],
    "JavaScript": ["javascript"],
    "TypeScript": ["typescript", "ts"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "oracle", "sql server", "sqlite"],
    "Redis": ["redis"],
    "MongoDB": ["mongodb"],
    "Linux": ["linux", "unix"],
    "Docker": ["docker", "容器化"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    "MyBatis": ["mybatis"],
    "微服务": ["微服务", "microservice", "microservices"],
    "Kafka": ["kafka"],
    "Hadoop": ["hadoop", "hdfs"],
    "Spark": ["spark", "spark sql", "pyspark"],
    "Hive": ["hive"],
    "Flink": ["flink"],
    "机器学习": ["机器学习", "machine learning"],
    "深度学习": ["深度学习", "deep learning", "神经网络"],
    "自然语言处理": ["自然语言处理", "nlp", "文本挖掘"],
    "计算机视觉": ["计算机视觉", "图像识别", "cv算法"],
    "推荐系统": ["推荐系统", "推荐算法", "召回", "排序模型"],
    "数据挖掘": ["数据挖掘", "数据建模"],
    "数据可视化": ["数据可视化", "可视化", "echarts", "matplotlib"],
    "统计分析": ["统计分析", "假设检验", "回归分析", "统计建模"],
    "Excel": ["excel", "vlookup", "数据透视表"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "keras"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "大模型": ["大模型", "llm", "transformer", "bert"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "sass", "less"],
    "Vue": ["vue", "vue.js", "vue3"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "Webpack": ["webpack", "vite"],
    "小程序": ["小程序", "微信小程序", "uniapp"],
    "性能优化": ["性能优化", "首屏优化", "懒加载"],
    "测试": ["测试", "pytest", "junit", "自动化测试", "selenium"],
    "数据分析": ["数据分析", "数据清洗", "探索性分析"],
    "沟通协作": ["沟通", "协作", "团队合作"],
}

# 示例岗位类别模板
CATEGORIES = {
    "ml": {
        "name": "机器学习工程师",
        "title": "机器学习工程师（校招）",
        "min_edu": "本科",
        "min_years": 1,
        "majors": [
            "计算机科学与技术", "软件工程", "人工智能", "数据科学与大数据技术",
            "统计学", "自动化", "电子信息工程", "信息管理与信息系统",
        ],
        "required_skills": ["Python", "机器学习", "深度学习", "SQL"],
        "preferred_skills": ["PyTorch", "TensorFlow", "自然语言处理", "计算机视觉",
                             "推荐系统", "Docker", "Linux", "大模型"],
        "description": (
            "岗位职责：负责推荐与搜索场景下的模型研发，完成数据清洗、特征工程、"
            "模型训练、离线评估与线上部署；参与大模型应用探索。\n"
            "任职要求：本科及以上学历，计算机、软件工程、人工智能、数据科学、"
            "统计学等相关专业；1 年以上机器学习相关经验（优秀应届生可放宽）；"
            "熟悉 Python 与 SQL，掌握机器学习与深度学习基础，了解 PyTorch 或 TensorFlow；"
            "有 NLP、CV、推荐系统或大模型项目经验者优先，熟悉 Docker、Linux 者优先。"
        ),
    },
    "backend": {
        "name": "后端开发工程师",
        "title": "后端开发工程师（Java 方向）",
        "min_edu": "本科",
        "min_years": 1,
        "majors": [
            "计算机科学与技术", "软件工程", "网络工程", "信息安全",
            "信息管理与信息系统", "电子信息工程", "物联网工程",
        ],
        "required_skills": ["Java", "Spring Boot", "SQL", "Redis", "Linux"],
        "preferred_skills": ["Docker", "微服务", "Kafka", "MyBatis", "Kubernetes", "Python", "Go"],
        "description": (
            "岗位职责：负责业务系统后端服务的设计与开发，编写接口文档，参与数据库设计与优化，"
            "保障线上服务稳定运行。\n"
            "任职要求：本科及以上学历，计算机、软件工程、网络工程、信息安全等相关专业；"
            "1 年以上后端开发经验；熟悉 Java、Spring Boot、SQL 与 Redis，了解 Linux 常用命令；"
            "有微服务、Docker、Kafka、MyBatis 经验者优先。"
        ),
    },
    "data": {
        "name": "数据分析师",
        "title": "数据分析师（校招/社招）",
        "min_edu": "本科",
        "min_years": 0,
        "majors": [
            "统计学", "应用统计学", "数据科学与大数据技术", "计算机科学与技术",
            "软件工程", "信息管理与信息系统", "数学与应用数学", "电子商务",
        ],
        "required_skills": ["SQL", "Python", "Excel", "统计分析", "数据可视化"],
        "preferred_skills": ["Pandas", "Tableau", "Power BI", "机器学习", "数据分析", "数据挖掘"],
        "description": (
            "岗位职责：支撑业务指标体系建设，完成数据提取、清洗、分析与可视化，输出分析报告，"
            "为运营和产品决策提供数据支持。\n"
            "任职要求：本科及以上学历，统计学、数据科学、计算机、数学、信息管理等相关专业；"
            "熟悉 SQL、Python、Excel，掌握统计分析基础与数据可视化工具；"
            "有 Tableau、Power BI、Pandas、机器学习项目经验者优先。"
        ),
    },
    "frontend": {
        "name": "前端开发工程师",
        "title": "前端开发工程师",
        "min_edu": "本科",
        "min_years": 0,
        "majors": [
            "计算机科学与技术", "软件工程", "网络工程", "信息安全",
            "物联网工程", "电子信息工程", "信息管理与信息系统",
        ],
        "required_skills": ["JavaScript", "HTML", "CSS", "Vue"],
        "preferred_skills": ["React", "TypeScript", "Webpack", "Node.js", "小程序",
                             "性能优化", "Git"],
        "description": (
            "岗位职责：负责 Web 端与小程序端页面开发，与设计、后端协作完成需求交付，"
            "持续优化页面性能与用户体验。\n"
            "任职要求：本科及以上学历，计算机、软件工程、网络工程等相关专业；"
            "熟悉 JavaScript、HTML、CSS 与 Vue，了解 Git 协作流程；"
            "有 React、TypeScript、Webpack、Node.js、小程序或性能优化经验者优先。"
        ),
    },
}

CATEGORY_ORDER = ["ml", "backend", "data", "frontend"]

# 默认匹配度权重：模型得分 / 文本相似度 / 规则评分
DEFAULT_WEIGHTS = {"model": 0.50, "similarity": 0.25, "rule": 0.25}


def normalize_text(text):
    """基础文本归一化：统一换行、去掉零宽字符与多余空白。"""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_job_config(category_key, overrides=None):
    """由类别模板构造可编辑的岗位配置。"""
    tpl = CATEGORIES[category_key]
    config = {
        "category": category_key,
        "category_name": tpl["name"],
        "title": tpl["title"],
        "description": tpl["description"],
        "min_edu": tpl["min_edu"],
        "majors": list(tpl["majors"]),
        "min_years": tpl["min_years"],
        "must_skills": [],
        "required_skills": list(tpl["required_skills"]),
        "preferred_skills": list(tpl["preferred_skills"]),
        "weights": dict(DEFAULT_WEIGHTS),
    }
    if overrides:
        config.update(overrides)
    return config


def category_display(key):
    return CATEGORIES.get(key, {}).get("name", key)


def edu_rank_of(edu_text):
    """从文本中识别最高学历并返回 (学历名, 分值)。识别不到返回 (None, -1)。"""
    if not edu_text:
        return None, -1
    lowered = edu_text.lower()
    for edu in EDU_ORDER:
        for alias in EDU_ALIASES[edu]:
            if alias.lower() in lowered:
                return edu, EDU_RANK[edu]
    return None, -1


def major_relevance(resume_major, job_majors):
    """专业相关度：1.0 直接相关，0.65 泛理工科相关，0.15 不相关。"""
    if not resume_major:
        return 0.0
    m = resume_major.strip()
    for jm in job_majors or []:
        if jm and (jm in m or m in jm):
            return 1.0
    related_tokens = ("计算机", "软件", "数据", "人工智能", "信息", "电子", "通信",
                      "自动化", "统计", "数学", "网络", "物联网")
    if any(tok in m for tok in related_tokens):
        return 0.65
    return 0.15


def detect_majors(text):
    """在文本中识别专业名称，按出现顺序返回。"""
    found = []
    for major in MAJOR_KEYWORDS:
        if major in text:
            found.append(major)
    return found


def extract_skills(text):
    """在文本中匹配技能词典，返回规范技能名列表（按词典顺序）。"""
    if not text:
        return []
    lowered = text.lower()
    matched = []
    for skill, aliases in SKILLS.items():
        hit = False
        for alias in aliases:
            a = alias.lower()
            if re.search(r"[a-z0-9]", a):
                pattern = r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])"
                if re.search(pattern, lowered):
                    hit = True
                    break
            else:
                if a in lowered:
                    hit = True
                    break
        if hit:
            matched.append(skill)
    return matched


def split_csv_text(value):
    """把逗号/顿号/空格分隔的技能字符串拆成列表。"""
    if not value:
        return []
    parts = re.split(r"[,，、;；\s]+", value)
    return [p.strip() for p in parts if p.strip()]


def parse_number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
