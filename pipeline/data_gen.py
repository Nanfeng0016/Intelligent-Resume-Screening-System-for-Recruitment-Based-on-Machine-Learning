# -*- coding: utf-8 -*-
"""合成脱敏简历数据生成器。

正式版说明：本项目不附带真实简历数据。训练与评估所用简历由本模块按固定
随机种子合成，姓名、学校、公司均为虚构，不包含任何真实个人信息；生成结果
可复现，并带有字段级真值与通过初筛标签，用于建立可审查的基线数据集。
"""
import random

from .common import (CATEGORIES, EDU_RANK, MAJOR_KEYWORDS, SKILLS,
                     detect_majors, edu_rank_of, major_relevance)

SURNAMES = ["张", "王", "李", "赵", "刘", "陈", "杨", "黄", "周", "吴", "徐", "孙",
            "马", "朱", "胡", "郭", "何", "林", "罗", "高", "郑", "梁", "谢", "宋",
            "唐", "许", "韩", "冯", "邓", "曹", "彭", "曾", "田", "董", "潘", "袁"]
GIVEN = ["伟", "芳", "娜", "敏", "静", "强", "磊", "洋", "艳", "勇", "军", "杰",
         "涛", "明", "超", "秀英", "霞", "平", "刚", "桂英", "文轩", "晓东", "雨桐",
         "思远", "子涵", "俊杰", "佳怡", "浩然", "欣怡", "宇航", "梦琪", "博文"]

SCHOOLS = ["兰州工业学院", "兰州理工大学", "兰州交通大学", "西北师范大学", "兰州大学",
           "西安电子科技大学", "西安理工大学", "成都信息工程大学", "重庆邮电大学",
           "北京信息科技大学", "南京邮电大学", "杭州电子科技大学", "河南科技大学",
           "山东理工大学", "桂林电子科技大学", "湖北工业大学", "安徽理工大学",
           "沈阳工业大学", "哈尔滨理工大学", "昆明理工大学"]

COMPANIES = ["云帆科技有限公司", "智联数据服务有限公司", "星河软件有限公司",
             "启明信息技术有限公司", "北辰网络科技有限公司", "青禾智能科技有限公司",
             "远航电子商务有限公司", "博远科技股份有限公司", "恒信数据有限公司",
             "锐思软件有限公司"]

PROJECT_POOL = {
    "ml": [
        ("用户行为预测与推荐系统", ["Python", "Pandas", "Scikit-learn", "XGBoost"]),
        ("中文评论情感分析平台", ["Python", "PyTorch", "自然语言处理"]),
        ("商品图像分类与检索", ["PyTorch", "计算机视觉", "Docker"]),
        ("企业知识问答助手", ["大模型", "PyTorch", "自然语言处理"]),
        ("门店销量预测项目", ["Python", "SQL", "LightGBM"]),
        ("垃圾邮件识别系统", ["Python", "Scikit-learn", "机器学习"]),
        ("多模态推荐模型实验", ["推荐系统", "TensorFlow", "Linux"]),
    ],
    "backend": [
        ("电商订单中心后端服务", ["Java", "Spring Boot", "SQL", "Redis"]),
        ("企业权限管理平台", ["Java", "Spring Boot", "MyBatis", "SQL"]),
        ("高并发秒杀系统", ["Java", "Redis", "Kafka", "Docker"]),
        ("微服务网关与注册中心", ["微服务", "Spring Boot", "Kubernetes", "Linux"]),
        ("日志采集与分析平台", ["Java", "Kafka", "SQL", "Linux"]),
        ("校园二手交易平台", ["Java", "Spring Boot", "SQL", "Redis"]),
        ("支付对账批处理系统", ["Java", "SQL", "Linux"]),
    ],
    "data": [
        ("电商销售数据分析看板", ["SQL", "Python", "Pandas", "Tableau"]),
        ("用户留存与流失分析", ["SQL", "Python", "统计分析", "数据可视化"]),
        ("零售门店经营分析", ["Excel", "SQL", "Power BI"]),
        ("A/B 实验效果评估", ["Python", "统计分析", "数据可视化"]),
        ("供应链库存预测分析", ["Python", "Pandas", "机器学习"]),
        ("运营指标体系建设", ["SQL", "Excel", "数据可视化"]),
        ("用户画像标签分析", ["SQL", "Python", "数据挖掘"]),
    ],
    "frontend": [
        ("企业官网重构项目", ["JavaScript", "HTML", "CSS", "Vue"]),
        ("电商管理后台前端", ["Vue", "JavaScript", "Webpack", "Git"]),
        ("微信小程序点餐系统", ["小程序", "JavaScript", "CSS"]),
        ("可视化大屏开发", ["Vue", "JavaScript", "数据可视化"]),
        ("组件库与主题定制", ["React", "TypeScript", "Webpack"]),
        ("移动端 H5 活动页", ["JavaScript", "HTML", "CSS", "性能优化"]),
        ("在线教育平台前端", ["Vue", "Node.js", "Git"]),
    ],
}

CERT_POOL = ["英语四级", "英语六级", "计算机二级", "软考中级", "全国大学生数学建模竞赛",
             "蓝桥杯省赛二等奖", "校级优秀学生干部", "国家励志奖学金"]

ROLE_TEXT = {
    "ml": "负责数据清洗、特征工程与模型训练，参与离线评估和线上部署，使用 Python、SQL 完成日常分析。",
    "backend": "负责接口设计与业务开发，参与数据库优化和线上问题排查，使用 Java、Spring Boot 与 Redis。",
    "data": "负责业务指标分析与报表搭建，使用 SQL、Python 完成数据提取、清洗和可视化。",
    "frontend": "负责页面开发与交互实现，配合后端完成接口联调，持续优化页面加载性能。",
}

EDU_POOL = ["大专", "本科", "本科", "本科", "硕士", "硕士", "博士"]
OTHER_MAJORS = ["会计学", "市场营销", "汉语言文学", "机械工程", "英语", "工商管理", "电子商务"]
LAYOUTS = ["A", "B", "C", "D"]


def _rand_name(rng):
    return rng.choice(SURNAMES) + rng.choice(GIVEN)


def _choose_major(rng, job, base):
    if rng.random() < 0.35 + 0.45 * base:
        return rng.choice(job["majors"])
    return rng.choice(OTHER_MAJORS + job["majors"])


def _choose_edu(rng, job, base):
    # 拟合度越高，高学历概率越大
    if base > 0.72 and rng.random() < 0.45:
        return rng.choice(["硕士", "博士"])
    if base < 0.28 and rng.random() < 0.55:
        return rng.choice(["大专", "本科"])
    return rng.choice(EDU_POOL)


def _choose_years(rng, job, base):
    if base < 0.25:
        return rng.choice([0, 0, 1, 1, 2])
    if base < 0.55:
        return rng.choice([0, 1, 1, 2, 2, 3, 3, 4])
    return rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10])


def _choose_skills(rng, job, base):
    required = job["required_skills"]
    preferred = job["preferred_skills"]
    p_req = min(1.0, max(0.15, 0.20 + 0.85 * base + rng.uniform(-0.12, 0.12)))
    p_pref = min(1.0, max(0.10, 0.15 + 0.60 * base + rng.uniform(-0.12, 0.12)))
    picked = []
    for s in required:
        if rng.random() < p_req:
            picked.append(s)
    for s in preferred:
        if rng.random() < p_pref:
            picked.append(s)
    # 再随机补充 0-3 个词典内其他技能
    extras = [s for s in SKILLS if s not in picked]
    rng.shuffle(extras)
    for s in extras[:rng.randint(0, 3)]:
        picked.append(s)
    return picked


def _build_projects(rng, job, base):
    count = rng.randint(0, 4)
    if base < 0.3:
        count = rng.randint(0, 2)
    elif base > 0.7:
        count = rng.randint(2, 4)
    pool = PROJECT_POOL[job["category"]]
    projects = []
    for _ in range(count):
        title, techs = rng.choice(pool)
        # 项目技术栈里补 0-2 个候选人技能，让项目描述与技能字段互相呼应
        projects.append({"title": title, "techs": list(techs)})
    return projects


def _build_certs(rng, base):
    count = rng.randint(0, 3)
    if base > 0.6:
        count = rng.randint(1, 3)
    return rng.sample(CERT_POOL, k=count)


def _work_text(rng, job, years):
    if years <= 0:
        return "应届毕业生，暂无正式工作经验，参与过课程设计与竞赛项目。"
    company = rng.choice(COMPANIES)
    role = job["name"]
    return "{:.0f}.07-2024.07  {}  {}\n{}".format(2024 - years, company, role, ROLE_TEXT[job["category"]])


def _projects_text(projects):
    if not projects:
        return "暂无独立项目经历，参与过课程实践。"
    lines = []
    for i, p in enumerate(projects, 1):
        lines.append("{}. 项目名称：{}；技术栈：{}；职责：完成需求分析、核心功能实现与效果评估。".format(
            i, p["title"], "、".join(p["techs"])))
    return "\n".join(lines)


def _skills_text(skills):
    return "、".join(skills) if skills else "暂无明确技能描述"


def _self_eval(base, job):
    if base > 0.7:
        return "学习能力强，具备扎实的{}基础，能够独立完成项目交付，乐于沟通协作。".format(job["name"])
    if base > 0.4:
        return "有一定{}基础，愿意持续学习，能够配合团队完成开发任务。".format(job["name"])
    return "希望进入{}方向，正在系统学习相关技能。".format(job["name"])


def _build_text(resume, layout, rng):
    name = resume["name"]
    edu = resume["education"]
    school = resume["school"]
    major = resume["major"]
    grad_year = resume["grad_year"]
    years = resume["years"]
    job = dict(CATEGORIES[resume["category"]], category=resume["category"])
    projects_text = _projects_text(resume["projects"])
    skills_text = _skills_text(resume["skills"])
    certs_text = "、".join(resume["certs"]) if resume["certs"] else "暂无"
    self_eval = _self_eval(resume["base"], job)
    edu_start = grad_year - (5 if edu == "博士" else 3 if edu == "硕士" else 4 if edu == "本科" else 3)

    if layout == "A":
        return """姓名：{name}
求职意向：{job}
工作年限：{years}年
最高学历：{edu}

教育背景
{start}.09-{end}.06  {school}  {major}  {edu}
主修课程：数据结构、数据库原理、操作系统、计算机网络。

工作经历
{work}

项目经历
{projects}

专业技能
{skills}

证书与荣誉
{certs}

自我评价
{self_eval}""".format(name=name, job=job["title"], years=years, edu=edu, start=edu_start,
                       end=grad_year, school=school, major=major, work=_work_text(rng, job, years),
                       projects=projects_text, skills=skills_text, certs=certs_text,
                       self_eval=self_eval)

    if layout == "B":
        return """【基本信息】
姓名：{name}
求职意向：{job}
最高学历：{edu}

【教育经历】
学校：{school}
专业：{major}
学历：{edu}
毕业时间：{grad_year}年

【工作经验】
工作年限：{years}年
{work}

【项目经验】
{projects}

【技能证书】
技能：{skills}
证书：{certs}

【自我评价】
{self_eval}""".format(name=name, job=job["title"], edu=edu, school=school, major=major,
                       grad_year=grad_year, years=years,
                       work=_work_text(rng, job, years), projects=projects_text,
                       skills=skills_text, certs=certs_text, self_eval=self_eval)

    if layout == "C":
        # 布局 C：技能前置、工作经历只给起止时间，需从日期推断年限
        if years <= 0:
            work_c = "应届毕业生，暂无正式工作经验。"
        else:
            work_c = "{:.0f}.07-2024.07  {}  {}\n{}".format(
                2024 - years, rng.choice(COMPANIES), job["name"], ROLE_TEXT[resume["category"]])
        return """{name}
求职意向：{job}

专业技能
{skills}

教育背景
{start}.09-{end}.06  {school}  {major}  {edu}

工作经历
{work}

项目经历
{projects}

证书与荣誉
{certs}

自我评价
{self_eval}""".format(name=name, job=job["title"], skills=skills_text, start=edu_start,
                        end=grad_year, school=school, major=major, edu=edu, work=work_c,
                        projects=projects_text, certs=certs_text, self_eval=self_eval)

    # 布局 D：表格/竖线分隔式，字段名与字段值用 | 分隔
    return """姓名 | {name} | 最高学历 | {edu}
求职意向 | {job} | 工作年限 | {years}年

教育经历
学校 | {school} | 专业 | {major} | 学历 | {edu} | 毕业时间 | {grad_year}年
主修课程 | 数据结构、数据库原理、操作系统、计算机网络

工作经历
{work}

项目经历
{projects}

专业技能
{skills}

证书与荣誉
{certs}

自我评价
{self_eval}""".format(name=name, job=job["title"], edu=edu, years=years,
                       school=school, major=major, grad_year=grad_year,
                       work=_work_text(rng, job, years), projects=projects_text,
                       skills=skills_text, certs=certs_text, self_eval=self_eval)


def _compute_fit(resume, job, rng):
    required = job["required_skills"]
    preferred = job["preferred_skills"]
    skills = set(resume["skills"])
    skill_cov = len(skills & set(required)) / float(len(required))
    pref_cov = len(skills & set(preferred)) / float(len(preferred)) if preferred else 0.0
    major_rel = major_relevance(resume["major"], job["majors"])
    min_rank = EDU_RANK[job["min_edu"]]
    cur_rank = EDU_RANK[resume["education"]]
    edu_match = 1.0 if cur_rank >= min_rank else max(0.0, cur_rank / float(max(1, min_rank)) * 0.5)
    min_years = job["min_years"]
    if min_years <= 0:
        years_match = 1.0
    elif resume["years"] >= min_years:
        years_match = 1.0
    else:
        years_match = resume["years"] / float(min_years) * 0.4
    project_score = min(len(resume["projects"]), 4) / 4.0
    cert_score = min(len(resume["certs"]), 3) / 3.0
    noise = rng.gauss(0, 0.04)
    return (0.38 * skill_cov + 0.14 * pref_cov + 0.16 * major_rel + 0.10 * edu_match +
            0.10 * years_match + 0.06 * project_score + 0.06 * cert_score + noise)


def generate_resume(category, rng, layout=None, overrides=None, base=None):
    """生成一条合成简历（含文本与结构化真值）。"""
    job = CATEGORIES[category]
    job = dict(job, category=category)
    if base is None:
        base = rng.random()
    education = _choose_edu(rng, job, base)
    resume = {
        "category": category,
        "name": _rand_name(rng),
        "education": education,
        "school": rng.choice(SCHOOLS),
        "major": _choose_major(rng, job, base),
        "grad_year": rng.choice([2019, 2020, 2021, 2022, 2023, 2024, 2025]),
        "years": _choose_years(rng, job, base),
        "skills": _choose_skills(rng, job, base),
        "projects": _build_projects(rng, job, base),
        "certs": _build_certs(rng, base),
        "base": base,
        "layout": layout or rng.choice(LAYOUTS),
    }
    if overrides:
        resume.update(overrides)
    resume["text"] = _build_text(resume, resume["layout"], rng)
    resume["fit"] = _compute_fit(resume, job, rng)
    return resume


def generate_dataset(category, n=500, seed=42, positive_rate=0.23):
    """生成带标签的数据集：按综合拟合度排序，前 positive_rate 为通过初筛。"""
    rng = random.Random(seed)
    rows = [generate_resume(category, rng) for _ in range(n)]
    scores = sorted(r["fit"] for r in rows)
    idx = int(len(scores) * (1 - positive_rate))
    threshold = scores[min(idx, len(scores) - 1)]
    for r in rows:
        r["label"] = 1 if r["fit"] >= threshold else 0
    return rows


def generate_extraction_samples(category, n=80, seed=7):
    """生成用于“抽取结果 vs 标注真值”对比的样本，四种排版均衡覆盖。"""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        layout = LAYOUTS[i % len(LAYOUTS)]
        rows.append(generate_resume(category, rng, layout=layout))
    return rows
