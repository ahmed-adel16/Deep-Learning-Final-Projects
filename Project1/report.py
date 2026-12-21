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
heading('1. Problem and project objective')
paragraph('Given a photograph of a flower, the task is to predict its species from 104 possible labels. This is supervised multiclass image classification. An image is the input and its flower name is the expected output. For example, when the true label is 0, the correct name is pink primrose.')
paragraph('Our experiment asks how well a small CNN can learn from scratch, how much pretrained CNNs benefit from further training, whether combining CNN predictions improves accuracy, and how a vision-language model performs without flower-specific training.')
heading('2. From dataset to prediction')
grid(pd.DataFrame([
    ['01_Data.ipynb', 'Read labels, split and transform images'],
    ['02_CNNs.ipynb', 'Train CNNs and save the best weights'],
    ['03_Evaluation.ipynb', 'Select Qwen prompt and evaluate on test'],
    ['app.py', 'Use saved models to classify an uploaded photo']
], columns=['Project file', 'What it does']))
heading('3. Dataset and split')
paragraph('The course version of Petals to the Metal provides 12,753 labeled training PNGs and 3,712 separate test PNGs. The folder number gives the numeric class and Classes.txt provides its species name. We read both into a table of image paths and class IDs.')
grid(pd.DataFrame([
    ['Training', 10202, 'Learn model weights'],
    ['Validation', 2551, 'Choose settings, checkpoints and prompt'],
    ['Test', 3712, 'Measure final performance']
], columns=['Subset', 'Images', 'Purpose']))
paragraph('The stratified 80/20 split with seed 42 preserves approximately the same class proportions in training and validation. The test set is kept separate from all model and prompt selection. This gives every classifier the same final exam and measures performance on images not used to learn its weights.')
picture('files/dataset/samples.png', 330)
story.append(PageBreak())
heading('4. Image preparation')
paragraph('Computers represent a photograph as a grid of numbers. Each RGB pixel contains three color values. The Flowers dataset class reads a file in RGB format and prepares a tensor that PyTorch can process.')
grid(pd.DataFrame([
    ['Read RGB image', 'Three color channels'],
    ['Resize', '224 x 224 pixels for consistent CNN inputs'],
    ['ToTensor', '3 x 224 x 224; pixel values divided by 255'],
    ['Normalize', 'Subtract mean and divide by standard deviation'],
    ['DataLoader', 'Batch of up to 16 images and labels']
], columns=['Operation', 'Result']))
paragraph('We use ImageNet normalization with channel means [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225]. This matches the scale used by the pretrained CNNs. The numeric label stays unchanged.')
paragraph('Augmentation creates slightly different training views through random horizontal flips and rotations of up to 15 degrees. The flower label is preserved. This can encourage the network to recognize a species from different orientations. Validation and test pictures use resizing, tensor conversion and normalization without random augmentation, giving a consistent evaluation.')
heading('Class distribution')
picture('files/dataset/distribution.png', 450)
paragraph('Class sizes in the original training set range from 18 images of alpine sea holly to 782 images of iris. Some classes therefore contribute many more training examples than others. Overall accuracy can therefore hide poor performance on less common species. Macro F1, explained in the evaluation section, helps examine performance across all 104 classes. The split tables and class mapping are saved in files/dataset so the experiments can use the same data.')
story.append(PageBreak())
heading('5. How the custom CNN works')
paragraph('A convolutional neural network (CNN) learns spatial patterns from images. A convolution slides a small filter over the image and produces a feature map. Early filters can respond to color and edges. Deeper filters combine such responses into more complex shapes and textures, which may help distinguish petals and flower centers.')
grid(pd.DataFrame([
    ['Input', '3 x 224 x 224', 'RGB image tensor'],
    ['Block 1', '32 x 112 x 112', '32 filters, then pooling'],
    ['Block 2', '64 x 56 x 56', '64 filters, then pooling'],
    ['Block 3', '128 x 28 x 28', '128 filters, then pooling'],
    ['Global average pooling', '128 x 1 x 1', 'One average per feature map'],
    ['Flatten, dropout, linear', '104 scores', 'One score per flower class']
], columns=['Layer', 'Output shape', 'Role']))
paragraph('Each block contains a 3 x 3 convolution with padding 1, batch normalization, ReLU and 2 x 2 max pooling. Batch normalization helps keep activations on a manageable scale. ReLU replaces negative activations with zero and lets the network learn nonlinear relationships. Max pooling halves the spatial size while keeping strong local responses. Global average pooling reduces the final feature maps to 128 values.')
paragraph('Dropout randomly sets a fraction of the features to zero during training to discourage over-reliance on individual features. It is disabled during inference. A linear layer maps the 128 values to 104 scores (logits). Softmax converts the logits into probabilities that sum to one. The class with the highest score is the prediction.')
heading('6. How the weights learn')
paragraph('For every batch, we run a forward pass to get scores and use cross entropy to measure how far the predictions are from the known labels. Cross entropy equals the negative logarithm of the probability assigned to the true class. It becomes smaller when the model assigns higher probability to that class.')
paragraph('Backpropagation computes gradients of the loss with respect to trainable weights. Adam uses these gradients to update the weights. The learning rate controls the size of these updates. The training loop repeats the process over all batches. One complete pass through the training set is an epoch.')
paragraph('<font name="Courier">scores = model(images)<br/>loss = loss_fn(scores, labels)<br/>optimizer.zero_grad()<br/>loss.backward()<br/>optimizer.step()</font>')
paragraph('After each epoch, we run the validation images in evaluation mode without gradient updates. We record both training and validation loss and accuracy and save the weight file. The checkpoint with the highest validation accuracy is restored for the next stage or selected for final testing.')
story.append(PageBreak())
heading('7. Transfer learning with pretrained CNNs')
paragraph('ImageNet-pretrained networks already contain filters for useful visual patterns because they learned from a large collection of labeled images. We adapt these networks for 104 flowers by replacing their original classification heads with dropout and a trainable linear layer that outputs 104 logits.')
paragraph('<b>VGG11.</b> A sequence of small convolutions and pooling layers builds increasingly complex image features. We replace its large classifier with a compact head and use global average pooling to obtain 512 features.')
paragraph('<b>ResNet18.</b> Residual blocks learn a change to their input and add it through shortcut connections, which help gradients pass through the network. The final feature vector feeds the new 104-class head.')
paragraph('<b>GoogLeNet.</b> Inception modules apply multiple filter sizes in parallel, helping capture features at different scales. We replace its final fully connected layer and disable auxiliary classifiers for this experiment.')
heading('Frozen backbone and fine-tuning')
paragraph('We first freeze all pretrained feature layers and train the newly initialized head. The frozen layers keep their weights and run in evaluation mode. Then we restore the checkpoint with the best frozen-stage validation accuracy and train the head together with the last selected feature block. Earlier layers retain their original visual features. The selected blocks are VGG block 5, ResNet layer4 and GoogLeNet inception5b.')
heading('8. Experiment configurations')
grid(pd.DataFrame([
    ['Baseline', '0.001', '0.3'],
    ['Smaller learning rate', '0.0003', '0.3'],
    ['More dropout', '0.001', '0.5']
], columns=['Setting', 'Learning rate', 'Dropout']))
paragraph('We change one setting at a time relative to the baseline. The smaller learning rate takes gentler steps, which may help preserve pretrained features. Higher dropout increases regularization. The custom CNN uses all three settings with and without augmentation (6 stages). Each of the three pretrained CNNs uses all three settings with augmentation, first frozen and then fine-tuned (18 stages). Every stage runs 3 epochs using batches of 16. In total, we record 24 stages and 72 checkpoints.')
paragraph('This design lets us compare configurations with matching data, training duration and other settings. We select the best checkpoint within each architecture using validation accuracy. All CNNs use multiclass cross entropy and Adam.')
heading('Computing environment')
paragraph('Experiments ran locally on an Intel Core i5-10400F and NVIDIA GeForce RTX 5050 with 8 GB VRAM, using PyTorch 2.12.0 with CUDA 13.0 and torchvision 0.27.0.')
story.append(PageBreak())
heading('9. Qwen-VL and the ensemble')
paragraph('<b>Qwen-VL.</b> Qwen/Qwen2.5-VL-3B-Instruct processes an image with its vision encoder and generates text in response to an instruction. We use it directly without updating its weights on our flower dataset. This is zero-shot classification. We test two instructions on the same validation images.')
paragraph('<b>Basic:</b> What flower is this? Give only its common name.<br/><b>Constrained:</b> Return exactly one name from this list, with no explanation or punctuation. [All 104 flower names follow.]')
paragraph('We compare the returned text with the class list, ignoring case and surrounding whitespace. If it does not match any class name, we record -1 as invalid and count the answer as incorrect. We choose the prompt by validation accuracy before testing. Four-bit weights reduce memory usage on the 8 GB GPU. Evaluation processes batches of four images and generates up to 24 new tokens per answer.')
paragraph('<b>CNN ensemble.</b> We load the four CNN checkpoints selected by validation accuracy. Each produces 104 probabilities for the same image. We calculate the arithmetic mean of the four probability vectors, then select the species with the largest average probability. This can reduce the impact of an error made by a single classifier. We give each CNN equal weight. Qwen has a text output and is compared separately.')
paragraph('<font name="Courier">average = torch.stack(probabilities).mean(0)<br/>prediction = average.argmax(1)</font>')
heading('10. How we evaluate success')
paragraph('<b>Accuracy</b> is the fraction of images classified correctly. For example, 80 correct predictions out of 100 images correspond to 80% accuracy.')
paragraph('<b>Macro F1</b> treats every class equally. Precision asks what fraction of predictions of a species are correct, and recall asks what fraction of actual examples of that species were found. F1 combines precision and recall as 2 x precision x recall / (precision + recall), then macro F1 averages those scores across all 104 species.')
paragraph('<b>Confusion matrix</b> counts how frequently each true class is predicted as each other class. Diagonal entries are correct classifications, and off-diagonal entries reveal common mistakes. Invalid Qwen answers have a separate column.')
paragraph('<b>Inference time</b> includes preprocessing and excludes initial model loading. CNNs use batches of 16 and Qwen uses batches of four. The reported time per image is total processing time divided by the number of test images. Ensemble time includes all four CNN passes. Batch sizes and hardware influence the timings.')
story.append(PageBreak())
if Path('files/training/history.csv').exists():
    logs = pd.read_csv('files/training/history.csv')
    heading('11. Selecting the final CNN checkpoints')
    best = pd.read_csv('files/training/best.csv')
    grid(best[['name','stage','lr','dropout','epoch','val_acc']])
    paragraph(f'{len(logs)} epoch records across 24 training stages were saved. Each row gives the highest validation accuracy for its architecture.')
    groups = ['name','stage','lr','dropout','augment']
    summary = logs.groupby(groups, as_index=False).agg(accuracy=('val_acc','max'), seconds=('seconds','sum'))
    heading('Best validation accuracy by configuration')
    grid(summary)
    story.append(PageBreak())
    heading('12. What changed on validation?')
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
    paragraph('To interpret the matched comparisons above, a positive change means the second setting improved the best validation accuracy, measured in percentage points. The smaller learning rate is particularly effective during fine-tuning, even though the averages that include frozen training are lower.')
    heading('How training choices affected recognition')
    paragraph('ResNet18 reached 83.81% validation accuracy, followed by VGG11 at 82.48% and GoogLeNet at 80.13%. All three peaked after fine-tuning with learning rate 0.0003 and dropout 0.3. Under those same settings, ResNet18 improved from 64.25% with a frozen backbone to 83.81% after fine-tuning.')
    paragraph('The custom CNN peaked at 23.25%. At learning rate 0.001 and dropout 0.3, augmentation reduced its best validation accuracy to 22.66%. The same direction held in the other two matched runs. Three epochs may give the model too little time to learn from the extra variation.')
    paragraph('The pretrained models led by a wide margin. They also differ from the custom CNN in architecture and training budget. The experiment cannot isolate how much of the gap comes from pretraining alone.')
    heading('How to read the training curves')
    paragraph('An accuracy curve should generally rise while loss falls as the optimizer makes progress. A growing gap between training and validation accuracy can suggest overfitting. The selected custom CNN improved from 17.60% to 23.25% validation accuracy over its three epochs, with validation loss falling from 3.286 to 2.981. Its modest accuracy and continued improvement suggest that further training or a more capable architecture may help, but we did not test longer training.')
    story.append(PageBreak())
    heading('Training and validation curves for the selected runs')
    for row in best.itertuples():
        path = row.path.rsplit('_', 1)[0] + '.png'
        paragraph(f'{row.name} | {row.stage} | validation accuracy {row.val_acc:.2%}')
        picture(path, 315)
if complete:
    results = pd.read_csv('files/evaluation/results.csv')
    story.append(PageBreak())
    heading('13. Final test results')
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
    paragraph('Qwen often returned a broader name. It called wild geranium simply geranium 62 times. Both names are valid classes, so those are classification errors. A response outside the vocabulary counts as invalid and incorrect. Even with 4-bit weights, text generation took substantially longer per image than CNN classification in our evaluation.')
    heading('Reading the examples')
    paragraph('Each page shows three correct predictions above three errors in test order. In the ensemble examples, the correct pink primroses have a visible center. One pink primrose predicted as wild rose appears small among foliage. A bee obscures the center of another pink primrose predicted as morning glory. Scale and occlusion may hide distinguishing details. These examples illustrate possible failure patterns, without estimating their prevalence.')
    paragraph('Matrix rows indicate true classes and columns indicate predictions. IDs follow classes.csv. Column 104 records invalid answers. Darker cells indicate larger counts on a logarithmic scale.')
    for row in results.itertuples():
        story.append(PageBreak())
        heading(row.model)
        paragraph('Frequent errors (true to predicted) ' + str(row.confused))
        picture('files/evaluation/'+row.model+'_examples.png', 355)
        picture('files/evaluation/'+row.model+'_matrix.png', 370)
    story.append(PageBreak())
    heading('14. Conclusion and limitations')
    paragraph('The ensemble classified 3,232 of the 3,712 test images correctly (87.07%), compared with ResNet18 at 3,113 (83.86%). Fine-tuning improved all three pretrained architectures across the matched configurations. Qwen demonstrates the ability to name flowers without task-specific CNN training, but its vocabulary mismatch and lower accuracy make it less suitable for this closed set of labels. The simple custom CNN provides a baseline with much less training capacity.')
    paragraph('The experiment uses one fixed data split, one seed, three epochs per training stage and a small hyperparameter grid. More training or different settings might alter the ranking. The architectures also differ in size and training stages, so the comparison cannot isolate the effect of pretraining alone. Scores are not calibrated guarantees of correctness. Unfamiliar species and other images may still be classified into one of the 104 known categories.')
    heading('Reproducing the experiments')
    paragraph('Run the data, training and evaluation notebooks in order. The repository includes the split tables, class list, epoch metrics, all 24 training curves and the selected checkpoint filenames. See REFERENCES.txt for the course dataset and weights.')
    heading('Local prediction')
    paragraph('Run python app.py from Project1 and open http://127.0.0.1:5050. Upload one flower photo and use the model tabs to compare predictions. Each CNN tab shows its five highest softmax scores, estimated processing time and class frequency. The ensemble tab averages the four CNNs. The Qwen tab loads the model when selected and uses the selected prompt on the same photo. The test accuracy changes with the active tab; Qwen returns text and flags unmatched names. The models can still predict a flower for unrelated images.')
    heading('Resources')
    paragraph('Repository: https://github.com/ahmed-adel16/Deep-Learning-Final-Projects/tree/main/Project1')
    paragraph('Model: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct')
    paragraph('Course dataset: https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e')
    for line in Path('REFERENCES.txt').read_text().splitlines():
        if line.startswith('https://drive.google.com/file'):
            paragraph(f'<link href="{line}" color="#154E54">{line}</link>')
if not complete:
    Path('archive').mkdir(exist_ok=True)
SimpleDocTemplate('files/Report.pdf' if complete else 'archive/Interim_Report.pdf').build(story, onFirstPage=footer, onLaterPages=footer)
