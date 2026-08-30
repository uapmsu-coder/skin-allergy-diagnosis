import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
from datetime import datetime
import os
import requests

st.set_page_config(page_title="Skin Allergy Diagnosis", page_icon="🩺", layout="wide")

st.title("🩺 Диагностика кожных аллергий")
st.markdown("""
<div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
    <p style='font-size: 16px; margin: 0;'>
        📸 Загрузите фотографию — <b>нейросеть</b> определит тип заболевания.
    </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📊 О проекте")
    st.markdown("""
    **🎯 Задача:** Классификация 9 типов кожных аллергий
    **🧠 Модель:** EfficientNet-B3 (Transfer Learning)
    **📈 Точность:** 78.2%
    **📁 Датасет:** 10,084 изображений
    """)
    st.divider()
    with st.expander("📋 Классы заболеваний"):
        st.write("🔴 Экзема (Eczema)")
        st.write("🟠 Атопический дерматит (Atopic Dermatitis)")
        st.write("🟡 Контактный дерматит (Poison Ivy)")
        st.write("🟢 Лекарственная сыпь (Exanthems)")
        st.write("🔵 Крапивница (Urticaria Hives)")
        st.write("🟣 Лишай (Lichen)")
        st.write("🟤 Псориаз (Psoriasis)")
        st.write("⚪ Волчанка (Lupus)")
        st.write("🔘 Васкулит (Vasculitis)")
    st.warning("⚠️ Модель не заменяет врача.")

class_names = ['Eczema', 'Atopic Dermatitis', 'Poison Ivy', 'Exanthems',
               'Urticaria Hives', 'Lichen', 'Psoriasis', 'Lupus', 'Vasculitis']

@st.cache_resource
def load_model():
    model_path = "efficientnet_b3_allergy.pth"

    # Если модель не найдена — скачиваем с Google Drive
    if not os.path.exists(model_path):
        with st.spinner("🔄 Скачиваем модель B3 с Google Drive (41 МБ)..."):
            # Прямая ссылка на скачивание (через Google Drive)
            url = "https://drive.google.com/uc?export=download&id=1Vy-TFF5QsPybSLcQ6HFQq2TCprh8xcl2"
            response = requests.get(url, stream=True)
            with open(model_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
        st.success("✅ Модель загружена!")

    # Загружаем модель в память
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.efficientnet_b3(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 9)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Загрузите фото", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Загруженное фото", use_container_width=True)

with col2:
    if uploaded_file is not None:
        if st.button("Диагностировать"):
            with st.spinner("🧠 Анализируем изображение..."):
                model, device = load_model()
                img_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
                pred_idx = np.argmax(probs)
                st.success(f"**Диагноз:** {class_names[pred_idx]}")
                st.metric("Уверенность", f"{probs[pred_idx]:.1%}")

                df = pd.DataFrame({'Класс': class_names, 'Вероятность': probs}).sort_values('Вероятность', ascending=True)
                fig = px.bar(df, x='Вероятность', y='Класс', orientation='h')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📤 Загрузите фото")

st.caption("🩺 Инструмент для образовательных целей. Не заменяет врача.")
