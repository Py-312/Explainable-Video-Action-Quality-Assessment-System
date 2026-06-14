import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LlmExplainer:
    def __init__(
        self,
        model_name="llm_models/Qwen2.5-0.5B-Instruct",
        device=None,
        max_words=256,
        use_llm=False,
    ):
        """
        说明：
        use_llm=False 时，系统使用稳定的模板解释，不调用本地大语言模型生成正文。
        这样可以避免大模型把 [43, 78, 95] 整个列表重复写到每个阶段里。

        如果你后面一定要启用本地千问模型，可以把 app.py 里的 LlmExplainer(...) 改成：
        LlmExplainer(model_name=..., use_llm=True)

        但毕业展示阶段，建议先保持 use_llm=False，保证网页结果稳定正确。
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model_name = model_name
        self.max_words = max_words
        self.use_llm = use_llm

        self.tokenizer = None
        self.model = None

        if self.use_llm:
            print(f"[LLM] loading model: {model_name}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_fast=False,
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if device == "cuda":
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                ).to(device)

            self.model.eval()
            print("[LLM] model loaded.")
        else:
            print("[LLM] use template explanation, local LLM generation disabled.")

    def _safe_float(self, value, default=0.0):
        try:
            return float(value)
        except Exception:
            return default

    def _safe_int(self, value, default=0):
        try:
            return int(value)
        except Exception:
            return default

    def _format_float(self, value, digits=2):
        try:
            return f"{float(value):.{digits}f}"
        except Exception:
            return str(value)

    def _get_list_item(self, values, index, default=None):
        if isinstance(values, (list, tuple)) and index < len(values):
            return values[index]
        return default

    def _build_stage_data(self, result: dict):
        """
        构造三个阶段的一一对应数据。

        关键点：
        keyframe_indices 是三个阶段分别对应的关键帧位置：
            keyframe_indices[0] -> 起跳阶段
            keyframe_indices[1] -> 空中阶段
            keyframe_indices[2] -> 入水阶段

        不能把整个 keyframe_indices 列表重复显示到每个阶段下面。
        """
        stage_names = result.get("stage_names", ["起跳阶段", "空中阶段", "入水阶段"])
        stage_scores = result.get("stage_scores", [])
        keyframe_indices = result.get("keyframe_indices", [])

        if not isinstance(stage_names, list) or len(stage_names) == 0:
            stage_names = ["起跳阶段", "空中阶段", "入水阶段"]

        if len(stage_names) < 3:
            stage_names = ["起跳阶段", "空中阶段", "入水阶段"]

        stage_data = []

        for i in range(3):
            stage_name = self._get_list_item(stage_names, i, f"第{i + 1}阶段")
            stage_score = self._get_list_item(stage_scores, i, None)
            keyframe_index = self._get_list_item(keyframe_indices, i, None)

            stage_data.append({
                "name": stage_name,
                "score": stage_score,
                "keyframe_index": keyframe_index,
            })

        return stage_data

    def _get_score_comment(self, score):
        """
        根据阶段分数给出谨慎、通用的文字说明。
        注意：这里不编造具体动作细节，只根据分数高低描述表现强弱。
        """
        score = self._safe_float(score, 0.0)

        if score >= 7.5:
            return "该阶段预测得分相对较高，说明模型认为该阶段整体表现较好。"
        elif score >= 6.0:
            return "该阶段预测得分处于中等偏上水平，说明该阶段表现相对稳定。"
        elif score >= 4.5:
            return "该阶段预测得分处于中等水平，说明该阶段仍有一定改进空间。"
        else:
            return "该阶段预测得分相对较低，说明该阶段可能是影响最终得分的重要因素。"

    def _get_uncertainty_comment(self, uncertainty):
        uncertainty = self._safe_float(uncertainty, 0.0)

        if uncertainty < 0.02:
            return "模型预测不确定性较低，说明本次预测结果相对稳定。"
        elif uncertainty < 0.05:
            return "模型预测不确定性处于中等范围，说明结果具有一定参考价值，但仍需结合视频内容综合判断。"
        else:
            return "模型预测不确定性相对较高，说明模型对该视频的判断稳定性较弱，建议谨慎参考该结果。"

    def build_template_explanation(self, result: dict) -> str:
        """
        使用稳定模板生成解释文本。
        这个函数会严格保证每个阶段只显示自己的一个关键帧位置。
        """
        final_score = self._safe_float(result.get("final_score", 0.0))
        judge_scores = result.get("judge_scores", [])
        worst_stage_name = result.get("worst_stage_name", "未知阶段")
        uncertainty = self._safe_float(result.get("uncertainty", 0.0))
        dd = self._safe_float(result.get("dd", 0.0))
        video_name = result.get("video_name", "当前视频")

        stage_data = self._build_stage_data(result)

        judge_scores_text = "、".join([
            self._format_float(x, 2) for x in judge_scores
        ]) if isinstance(judge_scores, list) and len(judge_scores) > 0 else "暂无"

        lines = []

        lines.append("### 总体评价")
        lines.append(
            f"本次评估视频为《{video_name}》，动作难度系数 DD 为 {dd:.2f}，"
            f"系统预测最终得分为 {final_score:.2f}。"
        )
        lines.append(
            f"七位裁判预测分分别为：{judge_scores_text}。"
        )
        lines.append(
            f"从阶段结果来看，系统判断相对薄弱的阶段为{worst_stage_name}。"
            f"{self._get_uncertainty_comment(uncertainty)}"
        )

        lines.append("")
        lines.append("### 分阶段分析")

        for item in stage_data:
            name = item["name"]
            score = item["score"]
            keyframe_index = item["keyframe_index"]

            score_text = self._format_float(score, 2) if score is not None else "暂无"
            keyframe_text = str(self._safe_int(keyframe_index)) if keyframe_index is not None else "暂无"

            lines.append(f"#### {name}")
            lines.append(f"- **阶段得分**：{score_text}")
            lines.append(f"- **关键帧位置**：{keyframe_text}")
            lines.append(f"- **阶段说明**：{self._get_score_comment(score)}")

        lines.append("")
        lines.append("### 关键问题定位")
        lines.append(
            f"根据三个阶段的预测分数，{worst_stage_name}是本次动作中相对需要关注的阶段。"
            "阶段得分较低并不表示系统已经识别出某个具体技术错误，"
            "而是说明该阶段的时空特征与高质量动作样本相比存在一定差异。"
        )
        lines.append(
            "关键帧位置表示模型在对应阶段中关注度较高的采样帧位置，"
            "可用于辅助定位模型判断时重点关注的视频片段。"
        )

        lines.append("")
        lines.append("### 改进建议")
        lines.append(
            "建议结合原始视频对低分阶段进行重点复查，关注起跳发力、空中姿态控制以及入水稳定性等方面。"
            "由于本系统基于数据驱动模型生成结果，评估结果适合作为训练分析和动作质量参考，"
            "不应直接等同于正式比赛裁判评分。"
        )

        return "\n".join(lines)

    def build_prompt(self, result: dict) -> str:
        """
        如果启用本地 LLM，则使用这个 prompt。
        这里已经把三个阶段的关键帧拆开，避免大模型重复整个列表。
        """
        final_score = self._safe_float(result.get("final_score", 0.0))
        judge_scores = [round(self._safe_float(x), 2) for x in result.get("judge_scores", [])]
        worst_stage_name = result.get("worst_stage_name", "未知阶段")
        uncertainty = self._safe_float(result.get("uncertainty", 0.0))
        dd = self._safe_float(result.get("dd", 0.0))
        video_name = result.get("video_name", "当前视频")

        stage_data = self._build_stage_data(result)

        stage_lines = []
        for item in stage_data:
            stage_lines.append(
                f"- {item['name']}：阶段得分 {self._format_float(item['score'], 2)}，"
                f"关键帧位置 {item['keyframe_index']}"
            )

        stage_text = "\n".join(stage_lines)

        prompt = f"""
你是一个跳水动作质量评估解释助手。请根据系统输出结果，生成正式、清晰、适合网页展示的中文说明。

要求：
1. 分成四个部分输出：总体评价、分阶段分析、关键问题定位、改进建议。
2. 必须严格依据给定结果，不要编造动作细节。
3. 不要修改任何分数。
4. 每个阶段只能显示该阶段对应的一个关键帧位置，不能把所有关键帧列表重复写到每个阶段下面。
5. 当不确定性较高时，措辞要更谨慎。
6. 语言自然、简洁、专业。

已知信息：
- 视频名称：{video_name}
- 动作难度系数 DD：{dd:.2f}
- 最终预测得分：{final_score:.2f}
- 七位裁判预测分：{judge_scores}
- 最差阶段：{worst_stage_name}
- 不确定性：{uncertainty:.4f}

三个阶段结果：
{stage_text}

补充说明：
- 三个阶段依次对应：起跳阶段、空中阶段、入水阶段。
- 不确定性越高，表示模型判断越不稳定。
- 阶段分越低，表示该阶段表现越弱。
- 关键帧位置是对应阶段的采样帧索引，只用于辅助解释模型关注位置。

请直接输出解释正文，不要输出额外前言。
        """.strip()

        return prompt

    @torch.no_grad()
    def generate_explanation(self, result: dict, max_words=None) -> str:
        """
        对外接口，app.py 调用的就是这个函数。

        默认 use_llm=False：
        直接返回稳定模板解释，确保关键帧不会重复错位。

        如果 use_llm=True：
        调用本地模型生成解释；如果生成失败，则自动退回模板解释。
        """
        if not self.use_llm:
            return self.build_template_explanation(result)

        if max_words is None:
            max_words = self.max_words

        try:
            prompt = self.build_prompt(result)

            messages = [
                {
                    "role": "system",
                    "content": "你是一个严谨、简洁、专业的跳水动作质量评估解释助手。"
                },
                {
                    "role": "user",
                    "content": prompt
                },
            ]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_words,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            if not answer:
                return self.build_template_explanation(result)

            return answer

        except Exception as e:
            print(f"[LLM] generate failed, fallback to template explanation: {e}")
            return self.build_template_explanation(result)