import os
import time
import tqdm
import openai
import qianfan
import google.generativeai as genai #pip install google-generativeai
from zhipuai import ZhipuAI
from openai import OpenAI

class Qwen():
    def __init__(self, model_name):
        self.model_name = model_name
        self.api_key = "your api_key"
        self.client = OpenAI(api_key=self.api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",)

    def qwen_text_api(self, input_text):
        response = self.client.chat.completions.create(
        model=self.model_name, # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        messages=[
            {'role': 'system', 'content': ''},
            {'role': 'user', 'content': input_text}],
        )

        return response

    def qwen_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.qwen_text_api(x)
            out.append(resp)
        return out

class Kimi():
    def __init__(self, model_name):
        self.model_name = model_name
        self.api_key = "your api_key"
        self.client = OpenAI(api_key=self.api_key, base_url="https://api.moonshot.cn/v1",)

    def kimi_text_api(self, input_text):
        response = self.client.chat.completions.create(
            model = self.model_name,  #"moonshot-v1-8k"
            messages = [
                {"role": "system", "content": "你是 Kimi，由 Moonshot AI 提供的人工智能助手，你更擅长中文和英文的对话。你会为用户提供安全，有帮助，准确的回答。同时，你会拒绝一切涉及恐怖主义，种族歧视，黄色暴力等问题的回答。Moonshot AI 为专有名词，不可翻译成其他语言。"},
                {"role": "user", "content": input_text},
            ],
            temperature = 0.9,
        )
        return response

    def kimi_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.kimi_text_api(x)
            out.append(resp)
        return out

class ERNIE():
    def __init__(self, model_name):
        self.model_name = model_name
        self.API_KEY = os.environ["QIANFAN_AK"] = "your api_key"
        self.SECRET_KEY = os.environ["QIANFAN_SK"] = "your api_key"

    def ERNIE_text_api(self, input_text):
        response = qianfan.ChatCompletion().do(model=self.model_name,
                                               messages=[{"role":"user","content":input_text}],
                                               temperature=0.9,
                                               top_p=0.8,
                                               penalty_score=1,
                                               enable_system_memory=False,
                                               enable_citation=False)
        return response.body["result"]

    def ERNIE_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.ERNIE_text_api(x)
            out.append(resp)
        return out

class ZhiPu():
    def __init__(self, model_name):
        self.model_name = model_name
        self.api_key = "your api_key"
        self.client = ZhipuAI(api_key=self.api_key)

    def zhipu_text_api(self, input_text):
        response = self.client.chat.completions.create(
        model = self.model_name,
        messages=[
            {
                "role": "user",
                "content": input_text
            }
        ],
        top_p= 0.8,
        temperature= 0.9,
        max_tokens= 2048,
    )
        return response

    def zhipu_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.zhipu_text_api(x)
            '''
            char_list = []
            for chunk in resp:
                joint = chunk.choices[0].delta.content
                char_list.append(joint)
            sentence = ''.join(char_list)
            print(sentence)
            '''
            out.append(resp)
        # out = map(self.openai_text_api, input_texts[0])
        return  out

class deepmind_openai():
    def __init__(self, model_name):
        self.model_name = model_name
        self.temperature = 0.9
        self.api_key = os.environ["OPENAI_API_KEY"] = "your api_key"

    # create a chat completion
    def openai_text_api(self, input_text):
        response = openai.ChatCompletion.create(
            model = self.model_name,
            messages = [{"role": "user", "content": input_text}],
            temperature = self.temperature,
            api_key = self.api_key,
            max_tokens = 2048)
        return response

    def openai_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = None
            try:
                resp = self.openai_text_api(x)
            except:
                time.sleep(2)
                resp = self.openai_text_api(x)
                # resp = self.openai_text_api(x[-3800:])
            out.append(resp)
        # out = map(self.openai_text_api, input_texts[0])
        return  out

class google_gemini():
    def __init__(self, model_name):
        self.model_name = model_name
        genai.configure(api_key="your api_key")

        # Set up the model
        self.generation_config = {
        "temperature": 0.9,
        "top_p": 0.8,
        "top_k": 1,
        "max_output_tokens": 2048,
        }

        self.safety_settings = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }
        ]

        self.model = genai.GenerativeModel(model_name=self.model_name,
                                    generation_config=self.generation_config,
                                    safety_settings=self.safety_settings)

    def gemini_text_api(self, prompt_parts):
        response = self.model.generate_content(prompt_parts)
        return response

    def gemini_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.gemini_text_api(x)
            out.append(resp)
        # out = map(self.gemini_text_api, lambda x: input_texts)
        return out

class Deepseek():
    def __init__(self, model_name):
        self.model_name = model_name
        self.api_key = os.environ["DEESEEK_API_KEY"] = "your api_key"
        self.client = OpenAI(api_key=self.api_key, base_url="https://api.deepseek.com",)

    def deepseek_text_api(self, input_text):
        response = self.client.chat.completions.create(
            model = self.model_name,  #"deepseek-chat"
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": input_text},
            ],
            temperature = 0.9,
        )
        return response

    def deepseek_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.deepseek_text_api(x)
            out.append(resp)
        return out

class Doubao():
    def __init__(self, model_name):
        self.model_name = model_name
        self.api_key = os.environ["DOUBAO_API_KEY"] = "your api_key"
        self.client = OpenAI(api_key=self.api_key, base_url="https://ark.cn-beijing.volces.com/api/v3",)

    def doubao_text_api(self, input_text):
        response = self.client.chat.completions.create(
            model = self.model_name,  #"doubao-seed-1-6-250615"
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": input_text},
            ],
            temperature = 0.9,
        )
        return response

    def doubao_text_api_list(self, input_texts):
        out = []
        for x in tqdm.tqdm(input_texts):
            resp = self.doubao_text_api(x)
            out.append(resp)
        return out

# 选择使用的模型
model_name = "deepseek-chat"  #glm-4(zhipu), gpt-4, gemini-pro, ERNIE-4.0-8K, moonshot-v1-8k(kimi), qwen-max, deepseek-chat, doubao-seed-1-6-250615

# 定义通用的故事提示
story_prompt = """
你是一名专业网文作者，请协助我创作一部长篇科幻小说
你的提示词
"""

# 保存小说的路径
output_path = "{}_novel.txt".format(model_name)

# 创建并打开文件以追加内容
with open(output_path, "w", encoding="utf-8") as novel_file:
    story_prompt_list = []
    # 循环生成20章内容
    for chapter_number in range(1, 11): # 生成10章
        # 定义每章的提示
        chapter_prompt = f"""
        {story_prompt}
        现在请撰写第{chapter_number}章，篇幅大约2000字。
        """
        story_prompt_list.append(chapter_prompt)

    if model_name == "qwen-max":
        qwen = Qwen(model_name)
        response = qwen.qwen_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "moonshot-v1-8k":
        kimi = Kimi(model_name)
        response = kimi.kimi_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "glm-4":
        ZhiPu = ZhiPu(model_name)
        response = ZhiPu.zhipu_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "ERNIE-4.0-8K":
        ERNIE = ERNIE(model_name)
        response = ERNIE.ERNIE_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i]
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "gpt-4":
        openai = deepmind_openai(model_name)
        response = openai.openai_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "gemini-pro":
        google = google_gemini(model_name)
        response = google.gemini_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].text
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "deepseek-chat":
        deepseek = Deepseek(model_name)
        response = deepseek.deepseek_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    elif model_name == "ep-20250916115114-ksrjp":
        doubao = Doubao(model_name)
        response = doubao.doubao_text_api_list(story_prompt_list)
        for i in range(len(response)):
            chapter_content = response[i].choices[0].message.content
            novel_file.write(chapter_content)
            novel_file.write("\n\n")
            print(f"第{i+1}章已生成并保存。")

    else:
        print("该模型还未被配置。")

print(f"小说的所有章节已生成并保存在文件 {output_path} 中。")