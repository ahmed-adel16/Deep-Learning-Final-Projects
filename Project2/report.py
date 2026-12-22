"""Create the visual report from measured Project 2 experiment files."""
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, Spacer, PageBreak

D = Path("files/dataset")
T = Path("files/training")
E = Path("files/evaluation")
GREEN = colors.HexColor("#174b3b")
PALE = colors.HexColor("#e9f1e8")
WIDTH = 492

def report():
    scores = pd.read_csv(E/"scores.csv")
    history = pd.read_csv(T/"history.csv")
    splits = pd.read_csv(D/"splits.csv")
    data = pd.read_json(D/"answers.jsonl", lines=True)
    names = scores.name.unique()
    complete = len(scores)==8 and len(history)==96
    story = []
    styles = getSampleStyleSheet()
    for key in ["Title", "Heading1", "Heading2", "BodyText"]:
        styles[key].textColor = colors.HexColor("#243d35")
    styles["Title"].fontSize = 26
    styles["Title"].leading = 30
    styles["Heading1"].fontSize = 20
    styles["Heading1"].leading = 25
    styles["Heading2"].fontSize = 13
    styles["BodyText"].fontSize = 10.5
    styles["BodyText"].leading = 14

    def paragraph(text):
        story.append(Paragraph(text, styles["BodyText"]))

    def heading(text):
        story.append(Paragraph(text, styles["Heading2"]))

    def page(title, intro=None):
        if story:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Heading1"]))
        if intro:
            paragraph(intro)

    def table(headers, rows, widths=None):
        t = Table([headers]+rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle([
            ("BACKGROUND",(0,0),(-1,0),GREEN), ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[PALE,colors.white]),
            ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE")
        ])
        story.append(t)
        story.append(Spacer(1,5))

    def picture(file,width=WIDTH):
        w,h=ImageReader(file).getSize()
        story.append(Image(file,width=width,height=width*h/w))
        story.append(Spacer(1,5))

    def plot(fig,width=WIDTH):
        buffer=BytesIO()
        fig.savefig(buffer,format="png",dpi=160,bbox_inches="tight",pad_inches=.15)
        plt.close(fig)
        buffer.seek(0)
        picture(buffer,width)

    def footer(canvas,doc):
        canvas.setFillColor(GREEN)
        canvas.rect(60,754,WIDTH,3,fill=1,stroke=0)
        canvas.setFont("Helvetica",9)
        canvas.drawString(60,34,"Alexandria National University  |  Deep Learning  |  Project 2")
        canvas.drawRightString(552,34,str(doc.page))

    story.append(Paragraph("Detecting AI-generated answers", styles["Title"]))
    paragraph("Deep Learning Project 2 | English HC3")
    if not complete:
        paragraph("<b>Interim report.</b> Only completed experiments are included.")
    heading("What are we building?")
    paragraph("A program that reads an English answer and estimates whether a person or ChatGPT wrote it. We compare four models using the original text and a cleaned version of the same text.")
    heading("Where the answers come from")
    paragraph("The English HC3 dataset contains questions from five topics. We keep the first nonempty human answer and ChatGPT answer for each eligible question. Human answers have label 0 and AI answers have label 1.")
    counts=splits.split.value_counts()
    table(["Questions","Answers","Human","AI"], [[f"{len(splits):,}",f"{len(data):,}",f"{(data.label==0).sum():,}",f"{(data.label==1).sum():,}"]],[123]*4)
    fig,axes=plt.subplots(1,2,figsize=(7.6,2.5))
    data.groupby('source').size().sort_values().plot.barh(ax=axes[0],color="#397555")
    axes[0].set_title("Answers by topic")
    axes[0].set_ylabel("")
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    axes[0].xaxis.set_major_locator(MaxNLocator(4))
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda value, _ : f"{value/1000:g}k"))
    train=data[data.split=="train"]
    axes[1].hist([train[train.label==0].words.clip(upper=600),train[train.label==1].words.clip(upper=600)],
                 bins=25,label=["Human","AI"],color=["#83a993","#174b3b"],alpha=.7)
    axes[1].set_title("Answer length (training)")
    axes[1].set_xlabel("Words (600+ grouped)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plot(fig)
    heading("Separate data for learning and testing")
    table(["Training (70%)","Validation (10%)","Test (20%)"], [
        [f"{2*counts['train']:,}",f"{2*counts['validation']:,}",f"{2*counts['test']:,}"]
    ],[164]*3)
    paragraph("Questions and duplicate answers are grouped before the split, so related examples cannot appear in different sets. We use seed 42, stratify by topic as far as possible and save split IDs. The test set is reserved for final evaluation.")

    page("Preparing and learning from text")
    heading("Original and preprocessed text")
    raw="The models are learning, and the answers are getting clearer!"
    from prepare import clean
    table(["Version","Example"],[["Original",raw],["Preprocessed",clean(raw)]],[106,386])
    paragraph("Cleaning lowercases text, removes punctuation and common stop words, and lemmatizes words using NLTK WordNet. We use the same cleaning for all splits. This can simplify wording but can also remove clues such as punctuation, negation and writing style.")
    heading("How the text enters a model")
    table(["Step","What happens"], [
        ["Tokenize","Split the answer into word or subword tokens."],
        ["Convert to IDs","Each token becomes a number."],
        ["Truncate / pad","Keep the first 96 tokens and pad shorter answers."],
        ["Attention mask","Mark real tokens and distinguish them from padding."],
        ["Predict","The model produces one AI score."]
    ],[113,379])
    paragraph("RNN and LSTM build a vocabulary of up to 10,000 tokens from training answers only. ID 0 is padding and ID 1 is unknown. BERT and RoBERTa use their own pretrained tokenizers. BERT base uncased lowercases its input even in the raw-text experiment.")
    heading("Training")
    table(["1. Read","2. Predict","3. Compare","4. Update"], [
        ["A batch of answers","One score per answer","Binary cross-entropy","Adam optimizer"]
    ],[123]*4)
    paragraph("Binary cross-entropy measures prediction error against the true label. Backpropagation adjusts trainable weights using Adam. One full pass through training answers is an epoch. We save the weights and record training/validation loss, accuracy and time after each epoch.")
    paragraph("For inference, sigmoid converts the score to an AI probability between 0 and 1. A probability of 50% or more predicts AI. Lower scores predict Human.")

    page("The four models")
    heading("RNN and LSTM: learning from scratch")
    table(["Input","Embedding","Memory","Output"], [
        ["96 token IDs","32 values per word","32 hidden units","1 AI score"]
    ],[123]*4)
    paragraph("RNN reads tokens one after another, carrying information from the previous word. LSTM adds gates that help it remember useful information over longer sequences. Both use the last non-padding output, dropout and a linear classifier.")
    heading("BERT and RoBERTa: using pretrained models")
    paragraph("These transformer encoders already learned language patterns from large text collections. They use context from the answer to create a 768-value representation of its first token.")
    table(["Required classifier head","Smaller alternative"], [
        ["768, 512, 256, 128, 64, 1","768, 64, 1"]
    ],[246,246])
    paragraph("Hidden layers use ReLU and dropout. First we freeze the encoder and train the classifier head. Fine-tuning starts from the best baseline frozen checkpoint and trains the last encoder block together with the head. Earlier blocks stay fixed to preserve pretrained language features.")
    heading("Experiment settings")
    table(["Experiment","Learning rate","Dropout"], [
        ["Baseline", "0.001", "0.2"],
        ["Smaller learning step", "0.0005", "0.2"],
        ["More dropout", "0.001", "0.5"],
        ["Transformer fine-tuning", "0.00002", "0.2"]
    ],[220,136,136])
    paragraph("Each model uses both raw and clean input. Transformers also compare the smaller head with the required head. Each stage uses three epochs. Batch size is 128 for RNN/LSTM and 16 for BERT/RoBERTa. Frozen transformer features are computed once and reused for head training.")
    paragraph(f"Recorded checkpoints: {len(history)} of 96. Recurrent experiments ran on CPU. Transformer experiments use an RTX 5050 (8 GB) with bfloat16 GPU calculations. Training times exclude validation and frozen-feature extraction.")

    for name in names:
        page(name+" | Training comparison","Solid lines show training scores. Dashed lines show validation scores. The bar chart compares learning rates under the baseline head and dropout.")
        for variant in ["raw","clean"]:
            winner=scores[(scores.name==name)&(scores.variant==variant)].iloc[0]
            stage=history[(history.name==name)&(history.variant==variant)]
            best=stage.loc[stage.val_accuracy.idxmax()]
            heading("Original text" if variant=="raw" else "Preprocessed text")
            picture(T/f"{name}_{variant}.png",410 if name in ["BERT","RoBERTa"] else WIDTH)
            paragraph(f"Best validation accuracy {best.val_accuracy:.2%}. Rate {best.lr}, dropout {best['drop']}, head {best['head']}, fine-tuned {best.tune}.")
        heading("Best validation accuracy by setting")
        rows=[]
        for key, group in history[history.name==name].groupby(["lr","drop","head","tune"]):
            raw_score=group[group.variant=="raw"].val_accuracy.max()
            clean_score=group[group.variant=="clean"].val_accuracy.max()
            rows.append([str(key[0]),str(key[1]),key[2],"Yes" if key[3] else "No",f"{raw_score:.2%}",f"{clean_score:.2%}"])
        table(["Rate","Dropout","Head","Tuned","Raw","Clean"],rows,[82]*6)
        r=scores[scores.name==name].set_index("variant")
        paragraph(f"On the held-out test set, cleaning changed accuracy by {100*(r.loc['clean','accuracy']-r.loc['raw','accuracy']):+.2f} percentage points.")
        if name in ['BERT','RoBERTa']:
            runs=history[(history.name==name)&(history.variant=='raw')]
            frozen=runs[(runs['lr']==.001)&(runs['drop']==.2)&(runs['head']=='deep')&(~runs.tune)].val_accuracy.max()
            tuned=runs[runs.tune].val_accuracy.max()
            small=runs[runs['head']=='small'].val_accuracy.max()
            paragraph(f"Raw-text fine-tuning changed best validation accuracy by {100*(tuned-frozen):+.2f} points. The smaller head changed it by {100*(small-frozen):+.2f} points at the same frozen settings.")

    page("Final test results","Each architecture and text version uses the checkpoint with the highest validation accuracy. Every selected model sees the same 9,526 test answers.")
    comparison=scores.copy()
    comparison["label"]=comparison.name+" / "+comparison.variant
    comparison=comparison.sort_values("accuracy")
    fig,ax=plt.subplots(figsize=(7.5,3.3))
    ax.barh(comparison.label,comparison.accuracy*100,color=["#174b3b" if v=="raw" else "#88a994" for v in comparison.variant])
    for i,score in enumerate(comparison.accuracy*100):
        ax.text(score+1,i,f"{score:.2f}%",va="center",fontsize=9)
    ax.set_xlim(0,107)
    ax.set_xlabel("Accuracy (%)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
    plot(fig)
    table(["Model","Text","Acc.","Prec.","Recall","Spec.","F1","ms"], [
        [r.name,r.variant,*[f"{100*v:.1f}" for v in [r.accuracy,r.precision,r.recall,r.specificity,r.f1]],f"{r.ms:.2f}"]
        for r in scores.itertuples()
    ],[91,55,58,58,58,58,57,57])
    paragraph("AI is the positive class. Accuracy is the share of correct answers. Precision asks how often an AI prediction is correct. Recall asks how many AI answers we detect. Specificity asks how many human answers we correctly recognize. F1 balances precision and recall. Values in the table are percentages except milliseconds per answer; timings use the CUDA GPU and exclude model loading and tokenization.")
    winner=scores.loc[scores.accuracy.idxmax()]
    paragraph(f"<b>Best test result:</b> {winner['name']} on {winner['variant']} text, with {winner.accuracy:.2%} accuracy and {winner.f1:.2%} F1.")

    for name in names:
        page(name+" | Correct answers and errors")
        picture(E/f"{name}_matrix.png",385)
        paragraph("A false positive is a human answer incorrectly labeled AI. A false negative is an AI answer incorrectly labeled human.")
        group=scores[scores.name==name]
        table(["Text","Human correct","False positive","False negative","AI correct"], [
            [r.variant,str(r.tn),str(r.fp),str(r.fn),str(r.tp)] for r in group.itertuples()
        ],[92,100,100,100,100])
        predictions=pd.read_csv(E/"predictions.csv")
        samples=predictions[(predictions.name==name)&(predictions.variant=="raw")]
        heading("Examples from the test set (original input)")
        for label,pred in [(0,0),(1,1),(0,1),(1,0)]:
            candidates=samples[(samples.label==label)&(samples.prediction==pred)].sort_values("words")
            if candidates.empty:
                continue
            row=candidates.iloc[len(candidates)//2]
            paragraph(f"<b>{'Correct' if label==pred else 'Incorrect'} | {'Human' if label==0 else 'AI'} predicted as {'Human' if pred==0 else 'AI'}</b>")
            original=data[(data.id==row.id)&(data.label==row.label)].raw.iloc[0]
            sample=escape(original[:110]+("..." if len(original)>110 else ""))
            paragraph(f"{sample}<br/><font size='9'>Question {row.id} | {row.source} | {row.words} words | AI score {row.probability:.1%}</font>")

    page("What makes detection difficult?")
    heading("Topic")
    picture(E/"source.png",WIDTH)
    heading("Text length")
    picture(E/"length.png",WIDTH)
    winner=scores.loc[scores.accuracy.idxmax()]
    topic=pd.read_csv(E/"source.csv")
    lengths=pd.read_csv(E/"length.csv")
    for chart,field in [(topic,"source"),(lengths,"length")]:
        rows=chart[(chart.name==winner["name"])&(chart.variant==winner.variant)]
        highest=rows.loc[rows["mean"].idxmax()]
        lowest=rows.loc[rows["mean"].idxmin()]
        paragraph(f"For {winner['name']} / {winner.variant}, {highest[field]} answers had {highest['mean']:.2%} accuracy and {lowest[field]} had {lowest['mean']:.2%}.")
    paragraph("Detection accuracy can change with the question topic and the length of an answer. Short answers have fewer style clues. Longer answers may contain more patterns, but our 96-token limit can remove useful context.")
    paragraph("A human can write formally and an AI can use casual wording. Cleaning can remove helpful style clues. HC3 contains ChatGPT answers from a particular collection, so performance may differ for newer generators, edited answers or other domains.")

    page("Conclusion and local demo")
    if complete:
        recurrent=scores[scores.name.isin(["RNN","LSTM"])].loc[lambda x:x.accuracy==x.accuracy.max()].iloc[0]
        transformer=scores[scores.name.isin(["BERT","RoBERTa"])].loc[lambda x:x.accuracy==x.accuracy.max()].iloc[0]
        paragraph(f"The best recurrent model was {recurrent['name']} ({recurrent.accuracy:.2%}). The best transformer was {transformer['name']} ({transformer.accuracy:.2%}).")
        raw=scores[scores.variant=="raw"].set_index("name")
        paragraph(f"On original text, LSTM ({raw.loc['LSTM','accuracy']:.2%}) beat RNN ({raw.loc['RNN','accuracy']:.2%}). RoBERTa ({raw.loc['RoBERTa','accuracy']:.2%}) beat BERT ({raw.loc['BERT','accuracy']:.2%}). Cleaning improved RNN but reduced accuracy for the other three models.")
        paragraph("Fine-tuning improved the original-text transformer results. Keep in mind that HC3 represents a particular collection of ChatGPT answers. A new AI model or writing domain can behave differently.")
    heading("Try the detector")
    paragraph("Run python app.py from Project2. Open http://127.0.0.1:5051, enter an English answer and select RNN, LSTM, BERT or RoBERTa. Switch between original and preprocessed text to compare the results.")
    paragraph("Predictions are estimates based on HC3, not proof of authorship.")
    heading("Project files")
    table(["File","Purpose"],[
        ["01_Start_here.ipynb","Data preparation and recurrent training"],
        ["02_Transformers.ipynb","Transformer training and experiments"],
        ["03_Results_and_inference.ipynb","Evaluation, figures and inference"],
        ["models.py","Model definitions, training and inference"],
        ["app.py","Local web app"],
        ["files/dataset/","Split IDs and dataset materials"],
        ["files/training/","Checkpoint logs, vocabularies, tokenizers"],
        ["files/evaluation/","Test scores, predictions and error analysis"],
        ["REFERENCES.txt","Dataset, model IDs and checkpoint links"]
    ],[170,322])
    heading("Resources")
    for title,url in [
        ("Project repository","https://github.com/ahmed-adel16/Deep-Learning-Final-Projects/tree/main/Project2"),
        ("English HC3 dataset","https://huggingface.co/datasets/Hello-SimpleAI/HC3"),
        ("BERT base","https://huggingface.co/google-bert/bert-base-uncased"),
        ("RoBERTa base","https://huggingface.co/FacebookAI/roberta-base")
    ]:
        paragraph(f'<link href="{url}" color="#174b3b"><u>{title}</u></link>')
    if Path("REFERENCES.txt").exists():
        lines=Path("REFERENCES.txt").read_text(encoding="utf-8-sig").splitlines()
        for index,line in enumerate(lines):
            if line.startswith("https://drive.google.com/file/"):
                paragraph(f'<link href="{line}" color="#174b3b"><u>{lines[index-1]}</u></link>')
    output=Path("files/Report.pdf") if complete else Path("archive/Interim_Report.pdf")
    SimpleDocTemplate(str(output),pagesize=(612,792),leftMargin=60,rightMargin=60,
                      topMargin=53,bottomMargin=50).build(story,onFirstPage=footer,onLaterPages=footer)
    print(output)

if __name__=="__main__":
    report()
