"""Run after notebook 01 for a draft or after 03 for measured results."""
from pathlib import Path
import pandas as pd
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, PageBreak
from reportlab.lib.utils import ImageReader

styles = getSampleStyleSheet()
styles['Heading2'].textColor = '#154E54'
styles['Heading2'].fontSize = 14
story = []
def footer(canvas, doc):
    canvas.setFont('Helvetica', 9)
    canvas.setFillColorRGB(.18, .32, .36)
    canvas.drawString(54, 32, 'Alexandria National University  /  Deep Learning  /  Project 1')
    canvas.drawRightString(540, 32, str(doc.page))
def heading(s):
    story.append(Paragraph(s, styles['Heading2']))
def paragraph(s):
    story.append(Paragraph(s, styles['BodyText']))
def picture(file, width):
    w, h = ImageReader(file).getSize()
    story.append(Image(file, width, width*h/w))

def grid(frame):
    rows = [frame.columns.tolist()] + frame.round(4).astype(str).values.tolist()
    story.append(Table(rows, style=[('FONTSIZE',(0,0),(-1,-1),8),
                                   ('BACKGROUND',(0,0),(-1,0),'#d6e9fa')]))

complete = Path('files/evaluation/results.csv').exists()
story.append(Paragraph('Classifying 104 flower species', styles['Title']))
if not complete:
    heading('Interim report | Test evaluation pending')
paragraph('We tested whether averaging four CNNs improves flower recognition and compared transfer learning with a small CNN trained from scratch. We also evaluated a vision-language model using two zero-shot prompts.' if complete else 'We compare four CNNs on flower recognition and select checkpoints using validation accuracy.')
heading('Dataset and preparation')
paragraph('The course version of Petals to the Metal contains 12,753 training PNGs and 3,712 separate test PNGs. Folder numbers 0 through 103 index Classes.txt. A stratified split with seed 42 assigns 10,202 images to training and 2,551 to validation. We resize RGB inputs to 224 by 224, scale pixels to [0, 1] and normalize each channel with ImageNet statistics. Augmented runs flip training images horizontally and rotate them up to 15 degrees.')
picture('files/dataset/samples.png', 395)
picture('files/dataset/distribution.png', 450)
story.append(PageBreak())
heading('Model design')
paragraph('The custom CNN learns from random weights. Each block uses a 3 by 3 convolution, batch normalization, ReLU and max pooling. Channels increase from 32 to 64 to 128. Global average pooling summarizes each channel. Dropout precedes a linear layer with 104 scores. Cross entropy penalizes low probability on the correct class.')
paragraph('VGG11 stacks small filters, ResNet18 adds residual shortcuts and GoogLeNet uses parallel branches at different scales. We replace the ImageNet classifiers with dropout and a linear layer. VGG also uses global average pooling to reduce memory. First only the new head learns. Next we restore the best frozen epoch and update the head and the last feature block together. The selected blocks are VGG block 5, ResNet layer4 and GoogLeNet inception5b. Earlier layers retain generic visual features.')
heading('Experimental design')
paragraph('Adam updates batches of 16 for three epochs per stage. The baseline uses learning rate 0.001 and dropout 0.3. Separate trials reduce the rate to 0.0003 or increase dropout to 0.5. The custom model runs with and without augmentation. Each pretrained CNN uses augmentation for both stages. We rank checkpoints by validation accuracy. The ensemble averages the four probability vectors.')
paragraph('Qwen/Qwen2.5-VL-3B-Instruct receives either a short naming instruction or the full list of allowed labels. Validation accuracy determines the prompt. We ignore case and surrounding whitespace. Other unmatched answers count as errors. Generating text sequentially requires the language model and vision encoder in memory. The full list also increases the input length.')
heading('Evaluation and limitations')
paragraph('Accuracy measures the fraction correct. Macro F1 averages class scores equally, including rare flowers. Inference time includes preprocessing and excludes model loading. Qwen uses 4-bit weights and batches of four images. CNNs process batches of 16. Timings measure average processing time per image at these batch sizes. The ensemble cost includes four separate passes. A single split and a short training budget limit conclusions about generalization and convergence.')
heading('Computing environment')
paragraph('Experiments ran locally using an Intel Core i5-10400F and an NVIDIA GeForce RTX 5050 with 8 GB VRAM. CNN training used PyTorch 2.12.0 with CUDA 13.0 and torchvision 0.27.0.')
if Path('files/training/history.csv').exists():
    logs = pd.read_csv('files/training/history.csv')
    heading('Selected CNN checkpoints on validation')
    best = pd.read_csv('files/training/best.csv')
    grid(best[['name','stage','lr','dropout','epoch','val_acc']])
    paragraph(f'{len(logs)} epoch records across 24 training stages were saved. Each row gives the highest validation accuracy for its architecture.')
    groups = ['name','stage','lr','dropout','augment']
    summary = logs.groupby(groups, as_index=False).agg(accuracy=('val_acc','max'), seconds=('seconds','sum'))
    story.append(PageBreak())
    heading('Best validation accuracy by configuration')
    grid(summary)
    heading('What changed on validation?')
    for name, group in summary.groupby('name'):
        def compare(column, first, second, description):
            keys = [k for k in groups if k != column]
            paired = group.pivot(index=keys, columns=column, values='accuracy')
            differences = (paired[second] - paired[first]).dropna()
            return f'{description} {100*differences.mean():+.2f} points'
        changes = [compare('lr', .001, .0003, 'reducing the learning rate'),
                   compare('dropout', .3, .5, 'raising dropout')]
        if name == 'Custom':
            changes.append(compare('augment', False, True, 'adding augmentation'))
        else:
            changes.append(compare('stage', 'frozen', 'fine', 'fine-tuning'))
        paragraph(name + ' mean change across matched settings, ' + ', '.join(changes) + '.')
    story.append(PageBreak())
    heading('How training choices affected recognition')
    paragraph('ResNet18 reached 83.81% validation accuracy, followed by VGG11 at 82.48% and GoogLeNet at 80.13%. All three peaked after fine-tuning with learning rate 0.0003 and dropout 0.3. Under those same settings, ResNet18 improved from 64.25% with a frozen backbone to 83.81% after fine-tuning.')
    paragraph('The custom CNN peaked at 23.25%. At learning rate 0.001 and dropout 0.3, augmentation reduced its best validation accuracy to 22.66%. The same direction held in the other two matched runs. Three epochs may give the model too little time to learn from the extra variation.')
    paragraph('The pretrained models led by a wide margin. They also differ from the custom CNN in architecture and training budget. The experiment cannot isolate how much of the gap comes from pretraining alone.')
    heading('Training and validation curves for the selected runs')
    for row in best.itertuples():
        path = row.path.rsplit('_', 1)[0] + '.png'
        paragraph(f'{row.name} | {row.stage} | validation accuracy {row.val_acc:.2%}')
        picture(path, 315)
if complete:
    results = pd.read_csv('files/evaluation/results.csv')
    story.append(PageBreak())
    heading('Final test results')
    table = results.drop(columns='confused').copy()
    for col in ['accuracy','invalid']:
        table[col] = table[col].map('{:.2%}'.format)
    table.columns = ['Model','Accuracy','Macro F1','ms / image','Invalid']
    grid(table)
    cnn = results.iloc[:4].sort_values('accuracy').iloc[-1]
    delta = results.iloc[4].accuracy - cnn.accuracy
    paragraph(f"The ensemble scored {delta*100:+.2f} percentage points relative to {cnn.model}, the strongest individual CNN on this test set.")
    heading('Zero-shot validation')
    for key in ['basic','constrained']:
        ans = pd.read_csv(f'files/evaluation/qwen_validation_{key}.csv')
        labels = pd.read_csv('files/dataset/validation.csv').label
        paragraph(f'{key} accuracy {(ans.prediction == labels).mean():.2%}, invalid {(ans.prediction == -1).mean():.2%}.')
    paragraph('The basic prompt asked for a common name. The constrained prompt listed all 104 labels and required a single exact choice. The list cut the invalid rate by 48.88 percentage points, but validation accuracy fell by 1.57 points. We selected the basic prompt before evaluating the test set.')
    heading('Interpretation')
    q = results[results.model == 'Qwen'].iloc[0]
    paragraph(f"Qwen used {q.ms_per_image:.1f} ms per photo and returned {q.invalid:.2%} invalid answers. The remaining {max(0,1-q.accuracy-q.invalid):.2%} of all answers were valid names assigned to the wrong flower.")
    paragraph('The ensemble made 119 more correct predictions than ResNet18, at roughly 5.3 times the processing time. ResNet18 offers a faster single-model option for the local uploader. The custom CNN had a particularly low macro F1, indicating uneven performance across classes.')
    paragraph('Qwen often returned a broader name. It called wild geranium simply geranium 62 times. Both names are valid classes, so those are classification errors. A response outside the vocabulary counts as invalid and incorrect. Even with 4-bit weights, sequential text generation took substantially longer than CNN classification.')
    heading('Reading the examples')
    paragraph('Each page shows three correct predictions above three errors in test order. In the ensemble examples, the correct pink primroses have a visible center. The mistaken wild rose is small among foliage, and a bee obscures the center of the flower labeled morning glory. Scale and occlusion may hide distinguishing details. These examples illustrate possible failure patterns, without estimating their prevalence.')
    paragraph('Matrix rows indicate true classes and columns indicate predictions. IDs follow classes.csv. Column 104 records invalid answers. Darker cells indicate larger counts on a logarithmic scale.')
    for row in results.itertuples():
        story.append(PageBreak())
        heading(row.model)
        paragraph('Frequent errors (true to predicted) ' + str(row.confused))
        picture('files/evaluation/'+row.model+'_examples.png', 355)
        picture('files/evaluation/'+row.model+'_matrix.png', 370)
    story.append(PageBreak())
    heading('Reproducing the experiments')
    paragraph('Run the data, training and evaluation notebooks in order. The repository includes the split tables, class list, epoch metrics, all 24 training curves and the selected checkpoint filenames. See REFERENCES.txt for the course dataset and weights.')
    heading('Local prediction')
    paragraph('Run python app.py from Project1 and open http://127.0.0.1:5050. The app compares all four selected CNNs, their probability average and the selected Qwen prompt on the same photo. It displays class counts and single-image processing times alongside the test metrics. CNNs show their five largest softmax scores. Qwen produces text, with unmatched names flagged as invalid. The models can still predict a flower for unrelated images.')
    heading('Resources')
    paragraph('Repository: https://github.com/ahmed-adel16/Deep-Learning-Final-Projects/tree/main/Project1')
    paragraph('Model: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct')
    for line in Path('REFERENCES.txt').read_text().splitlines():
        if line.startswith('https://drive.google.com/file'):
            paragraph(f'<link href="{line}" color="#154E54">{line}</link>')
if not complete:
    Path('archive').mkdir(exist_ok=True)
SimpleDocTemplate('files/Report.pdf' if complete else 'archive/Interim_Report.pdf').build(story, onFirstPage=footer, onLaterPages=footer)
