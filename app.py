
import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
from datetime import datetime
import gdown

st.set_page_config(page_title="Skin Allergy Diagnosis", page_icon="🩺", layout="wide")

st.title("🩺 Диагностика кожных аллергий")
st.markdown("""
<div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
    <p style='font-size: 16px; margin: 0;'>
        📸 Загрузите фотографию кожного высыпания — 
        <b>нейросеть</b> определит тип заболевания за секунды.
    </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📊 О проекте")
    st.markdown("""
    **🎯 Задача:**  
    Классификация 9 типов кожных аллергий
    
    **🧠 Модель:**  
    EfficientNet-B3 (Transfer Learning)
    
    **📈 Точность:**  
    **78.2%** на тестовом наборе
    
    **📁 Датасет:**  
    10,084 изображений
    """)
    st.divider()
    with st.expander("📋 Классы заболеваний", expanded=False):
        st.markdown("""
        🔴 Экзема (Eczema)  
        🟠 Атопический дерматит (Atopic Dermatitis)  
        🟡 Контактный дерматит (Poison Ivy)  
        🟢 Лекарственная сыпь (Exanthems)  
        🔵 Крапивница (Urticaria Hives)  
        🟣 Лишай (Lichen)  
        🟤 Псориаз (Psoriasis)  
        ⚪ Волчанка (Lupus)  
        🔘 Васкулит (Vasculitis)  
        """)
    st.divider()
    st.warning("""
    ⚠️ **Важно:**  
    Модель **не заменяет** врача.  
    Окончательный диагноз ставит **специалист**.
    """)
    st.caption(f"🕐 Обновлено: {datetime.now().strftime('%d.%m.%Y %H:%M')}")

class_names = ['Eczema', 'Atopic Dermatitis', 'Poison Ivy', 'Exanthems', 
               'Urticaria Hives', 'Lichen', 'Psoriasis', 'Lupus', 'Vasculitis']

@st.cache_resource
def load_model():
    with st.spinner("🔄 Загружаем модель с Google Drive..."):
        # Скачиваем модель с Google Drive
        url = "https://drive.google.com/uc?id=1Vy-TFF5QsPybSLcQ6HFQq2TCprh8xcl2"
        gdown.download(url, "efficientnet_b3_allergy.pth", quiet=False)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 9)
        model.load_state_dict(torch.load("efficientnet_b3_allergy.pth", map_location=device))
        model.to(device)
        model.eval()
        return model, device

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.subheader("📤 Загрузите фото")
    uploaded_file = st.file_uploader("Выберите файл", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="📸 Загруженное фото", use_container_width=True)

with col2:
    st.subheader("🔍 Результат диагностики")
    if uploaded_file is not None:
        if st.button("🔬 Диагностировать", type="primary", use_container_width=True):
            with st.spinner("🧠 Анализируем изображение..."):
                model, device = load_model()
                img_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
                pred_idx = np.argmax(probs)
                confidence = probs[pred_idx]
                st.success(f"### **Диагноз:** {class_names[pred_idx]}")
                st.metric("📊 Уверенность", f"{confidence:.1%}")
                df_probs = pd.DataFrame({'Класс': class_names, 'Вероятность': probs}).sort_values('Вероятность', ascending=True)
                fig = px.bar(df_probs, x='Вероятность', y='Класс', orientation='h', color='Вероятность', color_continuous_scale='RdYlGn', title='Распределение вероятностей')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                st.divider()
                st.subheader("📥 Экспорт результата")
                report = "=" * 50 + "\n"
                report += "🩺 ДИАГНОСТИКА КОЖНЫХ АЛЛЕРГИЙ\n"
                report += "=" * 50 + "\n\n"
                report += "📅 Дата: " + datetime.now().strftime("%d.%m.%Y %H:%M:%S") + "\n\n"
                report += "🔬 РЕЗУЛЬТАТ:\n"
                report += "   Диагноз: " + class_names[pred_idx] + "\n"
                report += "   Уверенность: " + f"{confidence:.1%}" + "\n\n"
                report += "📊 ВЕРОЯТНОСТИ:\n"
                for name, prob in zip(class_names, probs):
                    report += "   " + name + ": " + f"{prob:.1%}" + "\n"
                report += "\n" + "=" * 50 + "\n"
                report += "⚠️ ВАЖНО: Результат информационный. Обратитесь к врачу.\n"
                report += "=" * 50
                st.download_button(
                    label="📥 Скачать отчет",
                    data=report,
                    file_name="diagnosis_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt",
                    mime="text/plain",
                    use_container_width=True
                )
    else:
        st.info("📤 Загрузите фото слева")

st.divider()
st.caption("🩺 Инструмент для образовательных целей. Не заменяет врача.")
