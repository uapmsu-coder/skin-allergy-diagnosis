
import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
from datetime import datetime
import gdown

st.set_page_config(page_title="Skin Allergy Diagnosis", page_icon=":hospital:", layout="wide")

st.title("Diagnostika kozhnykh allergiy")
st.markdown("Zagruzite foto - neyroset opredelit tip zabolevaniya.")

with st.sidebar:
    st.header("O proekte")
    st.write("**Zadacha:** Klassifikatsiya 9 tipov kozhnykh allergiy")
    st.write("**Model:** EfficientNet-B3 (Transfer Learning)")
    st.write("**Tochnost:** 78.2%")
    st.write("**Dataset:** 10,084 izobrazheniy")
    st.divider()
    with st.expander("Klassy zabolevaniy"):
        st.write("Eczema")
        st.write("Atopic Dermatitis")
        st.write("Poison Ivy")
        st.write("Exanthems")
        st.write("Urticaria Hives")
        st.write("Lichen")
        st.write("Psoriasis")
        st.write("Lupus")
        st.write("Vasculitis")
    st.warning("Model ne zamenyaet vracha.")

class_names = ["Eczema", "Atopic Dermatitis", "Poison Ivy", "Exanthems",
               "Urticaria Hives", "Lichen", "Psoriasis", "Lupus", "Vasculitis"]

@st.cache_resource
def load_model():
    with st.spinner("Zagruzka modeli s Google Drive..."):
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

col1, col2 = st.columns(2)

with col1:
    st.subheader("Zagruzite foto")
    uploaded_file = st.file_uploader("Vyberite fayl", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Zagruzhennoe foto", use_container_width=True)

with col2:
    st.subheader("Rezultat diagnostiki")
    if uploaded_file is not None:
        if st.button("Diagnostirovat"):
            with st.spinner("Analiziruem..."):
                model, device = load_model()
                img_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
                pred_idx = np.argmax(probs)
                confidence = probs[pred_idx]
                st.success("Diagnoz: " + class_names[pred_idx])
                st.metric("Uverennost", f"{confidence:.1%}")
                
                df_probs = pd.DataFrame({"Klass": class_names, "Veroyatnost": probs})
                df_probs = df_probs.sort_values("Veroyatnost", ascending=True)
                fig = px.bar(df_probs, x="Veroyatnost", y="Klass", orientation="h", color="Veroyatnost", color_continuous_scale="RdYlGn")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                st.divider()
                st.subheader("Eksport rezultata")
                lines = []
                lines.append("=" * 60)
                lines.append("DIAGNOSTIKA KOZHNYKH ALLERGIY")
                lines.append("=" * 60)
                lines.append("")
                lines.append("Data: " + datetime.now().strftime("%d.%m.%Y %H:%M:%S"))
                lines.append("")
                lines.append("REZULTAT:")
                lines.append("  Diagnoz: " + class_names[pred_idx])
                lines.append("  Uverennost: " + f"{confidence:.1%}")
                lines.append("")
                lines.append("VEROYATNOSTI:")
                for name, prob in zip(class_names, probs):
                    lines.append("  " + name + ": " + f"{prob:.1%}")
                lines.append("")
                lines.append("=" * 60)
                lines.append("VAZHNO: Rezultat informatsionnyy. Obratites k vrachu.")
                lines.append("=" * 60)
                report_text = "\n".join(lines)
                st.download_button(
                    label="Skachat otchet",
                    data=report_text,
                    file_name="diagnosis_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt",
                    mime="text/plain",
                    use_container_width=True
                )
    else:
        st.info("Zagruzite foto")

st.caption("Instrument dlya obrazovatelnykh tseley. Ne zamenyaet vracha.")
