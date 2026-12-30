/*
 *    OISVM.java
 *
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
package moa.classifiers.oisvm;

import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.Random;
import java.util.Set;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.igngsvm.gng.GNG;
import moa.classifiers.igngsvm.gng.GUnit;
import moa.classifiers.ilvq.Ilvq;
import moa.classifiers.ilvq.Prototipo;
import moa.core.Measurement;
import moa.options.FloatOption;
import moa.options.IntOption;
import moa.options.WEKAClassOption;
import weka.classifiers.Classifier;
import weka.classifiers.UpdateableClassifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;

/**
 * Online Incremental Support Vector Machine (OI-SVM) for legacy MOA 2012 / Weka streams.
 *
 * <p>Reduces incoming blocks via Incremental Learning Vector Quantization
 * ({@link Ilvq}), merges the resulting prototypes {@code G} with retained
 * Support Vectors {@code SV} from the previous block, and retrains a Weka SVM
 * ({@code LibSVM} by default).</p>
 *
 * <p>References:</p>
 * <ul>
 *   <li>Jun Zheng, Hui Yu, Furao Shen, Jinxi Zhao. An Online Incremental
 *       Learning Support Vector Machine for Large-Scale Data. ICANN 2010,
 *       LNCS 6353, pp. 76-81.</li>
 *   <li>Chih-Chung Chang, Chih-Jen Lin. LIBSVM: A Library for Support Vector
 *       Machines. ACM TIST, 2(3):27, 2011.</li>
 * </ul>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class OISVM extends AbstractClassifier {

    private static final long serialVersionUID = 1L;

    public FloatOption lambdaOption = new FloatOption("lambda", 'l', "ILVQ insertion interval lambda.", 16);
    public IntOption maxAgeOption = new IntOption("maxAge", 'a', "ILVQ maximum edge age.", 16);
    public IntOption tsOption = new IntOption("blocksSize", 't', "Training block size.", 300);

    /**
     * Weka base classifier trained on each reduced block. When using Weka {@code SMO}
     * instead of {@code LibSVM}, configure a non-linear kernel (such as {@code RBFKernel}
     * or {@code PolyKernel -E 2.0}) so individual Support Vectors are retained across blocks.
     */
    public WEKAClassOption baseLearnerOption = new WEKAClassOption(
            "baseLearner",
            'b',
            "Weka SVM classifier to train.",
            Classifier.class,
            "weka.classifiers.functions.LibSVM");

    public Classifier svm;
    private transient ArrayList<Prototipo> G;
    public transient ArrayList<Prototipo> SV;

    public double sumOfReductionRatios = 0.0;
    public double meanReductionRatio = 0.0;
    public int blockIteration = 1;

    protected int numberInstances;
    protected Instances TS;
    protected Instances instancesBuffer;
    protected boolean isClassificationEnabled;
    protected boolean isBufferStoring;
    protected boolean m_debug = false;
    private transient boolean warnedLinearSmo;

    @Override
    public boolean isRandomizable() {
        return false;
    }

    @Override
    public void resetLearningImpl() {
        this.SV = new ArrayList<Prototipo>();
        this.G = new ArrayList<Prototipo>();
        this.sumOfReductionRatios = 0.0;
        this.meanReductionRatio = 0.0;
        this.blockIteration = 1;

        try {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
        } catch (Exception e) {
            System.err.println("Failed to initialize Weka classifier: " + e.getMessage());
        }

        this.numberInstances = 0;
        this.isClassificationEnabled = false;
        this.isBufferStoring = true;
        this.warnedLinearSmo = false;
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        if (inst == null || inst.classIsMissing() || !hasFiniteFeatures(inst)) {
            return;
        }

        try {
            if (this.numberInstances == 0) {
                this.instancesBuffer = new Instances(inst.dataset(), 0);
                if (this.svm instanceof UpdateableClassifier) {
                    this.svm.buildClassifier(this.instancesBuffer);
                    this.isClassificationEnabled = true;
                } else {
                    this.isBufferStoring = true;
                }
            }
            this.numberInstances++;

            if (this.svm instanceof UpdateableClassifier) {
                ((UpdateableClassifier) this.svm).updateClassifier(inst);
                return;
            }

            if (this.isBufferStoring) {
                this.instancesBuffer.add((Instance) inst.copy());
            }

            // Once a full block TS is buffered, compress it with ILVQ, merge with prior SVs, and retrain the SVM.
            if (this.instancesBuffer.numInstances() >= this.tsOption.getValue()) {
                Instances header = new Instances(inst.dataset(), 0);
                this.TS = new Instances(this.instancesBuffer);
                this.isBufferStoring = false;
                try {
                    this.G.clear();

                    // Extract labeled prototypes G from the current block TS via Incremental LVQ.
                    Ilvq ilvq = new Ilvq();
                    ilvq.resetLearningImpl();
                    ilvq.lambdaOption = this.lambdaOption;
                    ilvq.maxAgeOption = this.maxAgeOption;

                    Instances ilvqHeader = buildCanonicalClassLastHeader(header);
                    for (int i = 0; i < this.TS.numInstances(); i++) {
                        ilvq.trainOnInstanceImpl(toCanonicalIlvqInstance(this.TS.get(i), ilvqHeader));
                    }
                    this.G = ilvq.getG();

                    double blockRatio = (double) this.G.size() / (double) this.tsOption.getValue();
                    this.sumOfReductionRatios += blockRatio;
                    this.meanReductionRatio = this.sumOfReductionRatios / this.blockIteration;
                    this.blockIteration++;

                    // Combine new ILVQ prototypes G with Support Vectors retained from the previous block.
                    Instances combined = new Instances(header, this.G.size() + this.SV.size());
                    for (int i = 0; i < this.G.size(); i++) {
                        Prototipo proto = this.G.get(i);
                        combined.add(buildInstanceFromWeights(header, proto.w, proto.getClase()));
                    }
                    for (int i = 0; i < this.SV.size(); i++) {
                        Prototipo svProto = this.SV.get(i);
                        combined.add(buildInstanceFromWeights(header, svProto.w, svProto.getClase()));
                    }

                    if (combined.numInstances() == 0) {
                        combined = new Instances(this.TS);
                    }

                    // Train the base SVM on G U SV and extract the updated Support Vector set.
                    buildClassifier(combined);
                    this.isClassificationEnabled = true;

                    updateSupportVectors(combined);

                    if (this.m_debug) {
                        System.out.println("OISVM block trained at instance " + this.numberInstances
                                + " (|G|=" + this.G.size()
                                + ", |SV|=" + this.SV.size()
                                + ", meanReduction=" + this.meanReductionRatio + ")");
                    }
                } finally {
                    this.instancesBuffer = new Instances(header, 0);
                    this.isBufferStoring = true;
                }
            }
        } catch (Exception e) {
            if (this.m_debug) {
                e.printStackTrace();
            } else {
                System.err.println("OISVM training error: " + e.getMessage());
            }
        }
    }

    private boolean hasFiniteFeatures(Instance inst) {
        int classIdx = inst.classIndex();
        for (int i = 0; i < inst.numAttributes(); i++) {
            if (i == classIdx) {
                continue;
            }
            if (!Double.isFinite(inst.value(i))) {
                return false;
            }
        }
        return true;
    }

    /**
     * Builds a dense Weka instance matching {@link Ilvq}'s leading-attribute feature layout.
     */
    private Instance buildInstanceFromWeights(Instances header, double[] weights, int classLabel) {
        int numAttrs = header.numAttributes();
        int classIdx = header.classIndex();
        double[] vals = new double[numAttrs];
        int wPos = 0;
        for (int a = 0; a < numAttrs; a++) {
            if (a == classIdx) {
                continue;
            }
            double rawVal = (wPos < weights.length) ? weights[wPos++] : 0.0;
            if (header.attribute(a).isNominal()) {
                int maxIdx = Math.max(0, header.attribute(a).numValues() - 1);
                rawVal = Math.max(0, Math.min(maxIdx, (int) Math.round(rawVal)));
            }
            vals[a] = rawVal;
        }
        if (classIdx >= 0 && classIdx < numAttrs) {
            vals[classIdx] = classLabel;
        }
        DenseInstance out = new DenseInstance(1.0, vals);
        out.setDataset(header);
        return out;
    }

    private Instances buildCanonicalClassLastHeader(Instances header) {
        int numAttrs = header.numAttributes();
        int classIdx = header.classIndex();
        if (classIdx == numAttrs - 1) {
            return null;
        }
        ArrayList<Attribute> attrs = new ArrayList<Attribute>(numAttrs);
        for (int a = 0; a < numAttrs; a++) {
            if (a != classIdx) {
                attrs.add((Attribute) header.attribute(a).copy());
            }
        }
        if (classIdx >= 0 && classIdx < numAttrs) {
            attrs.add((Attribute) header.attribute(classIdx).copy());
        }
        Instances canonHeader = new Instances(header.relationName() + "_ilvq", attrs, 0);
        if (classIdx >= 0) {
            canonHeader.setClassIndex(canonHeader.numAttributes() - 1);
        }
        return canonHeader;
    }

    private Instance toCanonicalIlvqInstance(Instance sample, Instances canonHeader) {
        int numAttrs = sample.numAttributes();
        if (canonHeader == null && sample instanceof DenseInstance) {
            return sample;
        }
        Instances targetHeader = canonHeader != null ? canonHeader : sample.dataset();
        double[] packed = new double[numAttrs];
        int classIdx = sample.classIndex();
        int pos = 0;
        for (int a = 0; a < numAttrs; a++) {
            if (a == classIdx) {
                continue;
            }
            packed[pos++] = sample.value(a);
        }
        if (classIdx >= 0 && numAttrs > 0) {
            packed[numAttrs - 1] = sample.classValue();
        }
        DenseInstance out = new DenseInstance(sample.weight(), packed);
        out.setDataset(targetHeader);
        return out;
    }

    private int countDistinctClasses(Instances data) {
        Set<Integer> seen = new LinkedHashSet<Integer>();
        for (int i = 0; i < data.numInstances(); i++) {
            if (!data.get(i).classIsMissing()) {
                seen.add((int) data.get(i).classValue());
            }
        }
        return seen.size();
    }

    /**
     * Reconstructs dense Support Vectors from {@code LibSVM} or Weka {@code SMO} models.
     */
    private void updateSupportVectors(Instances trainingSet) {
        ArrayList<Prototipo> priorSV = new ArrayList<Prototipo>(this.SV);
        this.SV.clear();
        if (this.svm == null || trainingSet == null || trainingSet.numInstances() == 0) {
            return;
        }
        if (!extractSupportVectorsFromLibSVM(trainingSet)) {
            extractSupportVectorsFromSMO(trainingSet);
        }
        if (this.SV.isEmpty() && !priorSV.isEmpty() && countDistinctClasses(trainingSet) < 2) {
            this.SV.addAll(priorSV);
        }
    }

    private boolean extractSupportVectorsFromLibSVM(Instances trainingSet) {
        try {
            Field modelField = findField(this.svm.getClass(), "m_Model");
            if (modelField == null) {
                return false;
            }
            modelField.setAccessible(true);
            Object libSvmModel = modelField.get(this.svm);
            if (libSvmModel == null) {
                return true;
            }

            int[] label = (int[]) getField(libSvmModel, "label");
            int[] nSV = (int[]) getField(libSvmModel, "nSV");
            Object[][] svNodes = (Object[][]) getField(libSvmModel, "SV");
            if (label == null || nSV == null || svNodes == null) {
                return true;
            }

            Filter ntb = (Filter) getField(this.svm, "m_NominalToBinary");
            Filter flt = (Filter) getField(this.svm, "m_Filter");
            if (ntb != null || flt != null) {
                Filter rmv = Boolean.TRUE.equals(getField(this.svm, "m_noReplaceMissingValues"))
                        ? null
                        : (Filter) getField(this.svm, "m_ReplaceMissingValues");
                int nTrain = trainingSet.numInstances();
                double[][] filteredTrain = new double[nTrain][];
                int filteredAttrs = 0;
                for (int k = 0; k < nTrain; k++) {
                    Instance curr = (Instance) trainingSet.instance(k).copy();
                    if (rmv != null) {
                        rmv.input(curr);
                        rmv.batchFinished();
                        curr = rmv.output();
                    }
                    if (ntb != null) {
                        ntb.input(curr);
                        ntb.batchFinished();
                        curr = ntb.output();
                    }
                    if (flt != null) {
                        flt.input(curr);
                        flt.batchFinished();
                        curr = flt.output();
                    }
                    filteredAttrs = curr.numAttributes();
                    int fClassIdx = curr.classIndex();
                    double[] fVec = new double[filteredAttrs];
                    for (int a = 0; a < filteredAttrs; a++) {
                        if (a != fClassIdx && !curr.isMissing(a)) {
                            fVec[a] = curr.value(a);
                        }
                    }
                    filteredTrain[k] = fVec;
                }

                boolean[] used = new boolean[nTrain];
                for (int i = 0; i < svNodes.length; i++) {
                    int svClass = resolveLibSvmClass(i, nSV, label);
                    double[] svFiltered = new double[filteredAttrs];
                    for (int j = 0; j < svNodes[i].length; j++) {
                        Object node = svNodes[i][j];
                        int attrIdx = ((Number) getField(node, "index")).intValue() - 1;
                        if (attrIdx >= 0 && attrIdx < filteredAttrs) {
                            svFiltered[attrIdx] = ((Number) getField(node, "value")).doubleValue();
                        }
                    }
                    int bestIdx = matchFilteredTrainingRow(svFiltered, svClass, trainingSet, filteredTrain, used);
                    if (bestIdx >= 0) {
                        used[bestIdx] = true;
                        Instance origInst = trainingSet.instance(bestIdx);
                        this.SV.add(new Prototipo(GNG.extractFeatures(origInst), svClass));
                    }
                }
                return true;
            }

            int numAttrs = trainingSet.numAttributes();
            int classIdx = trainingSet.classIndex();
            int featLen = classIdx >= 0 ? (numAttrs - 1) : numAttrs;

            for (int i = 0; i < svNodes.length; i++) {
                double[] dense = new double[featLen];
                for (int j = 0; j < svNodes[i].length; j++) {
                    Object node = svNodes[i][j];
                    int oneBasedAttr = ((Number) getField(node, "index")).intValue();
                    double val = ((Number) getField(node, "value")).doubleValue();
                    int attrIdx = oneBasedAttr - 1;
                    if (attrIdx < 0 || attrIdx >= numAttrs || attrIdx == classIdx) {
                        continue;
                    }
                    int slot = (classIdx >= 0 && attrIdx > classIdx) ? (attrIdx - 1) : attrIdx;
                    if (slot >= 0 && slot < featLen) {
                        dense[slot] = val;
                    }
                }

                int svClass = resolveLibSvmClass(i, nSV, label);
                this.SV.add(new Prototipo(dense, svClass));
            }
            return true;
        } catch (Exception e) {
            if (this.m_debug) {
                e.printStackTrace();
            }
            return false;
        }
    }

    private int resolveLibSvmClass(int svIndex, int[] nSV, int[] label) {
        int previous = 0;
        for (int c = 0; c < nSV.length; c++) {
            if (svIndex < previous + nSV[c]) {
                return label[c];
            }
            previous += nSV[c];
        }
        return 0;
    }

    private int matchFilteredTrainingRow(
            double[] svFiltered, int svClass, Instances trainingSet, double[][] filteredTrain, boolean[] used) {
        int bestUnused = -1;
        double bestUnusedDist = Double.POSITIVE_INFINITY;
        int bestAny = -1;
        double bestAnyDist = Double.POSITIVE_INFINITY;
        for (int k = 0; k < filteredTrain.length; k++) {
            Instance cand = trainingSet.instance(k);
            if (cand.classIsMissing() || (int) cand.classValue() != svClass) {
                continue;
            }
            double distSq = GUnit.distSquared(svFiltered, filteredTrain[k]);
            if (distSq < bestAnyDist) {
                bestAnyDist = distSq;
                bestAny = k;
            }
            if (!used[k] && distSq < bestUnusedDist) {
                bestUnusedDist = distSq;
                bestUnused = k;
                if (distSq == 0.0) {
                    return k;
                }
            }
        }
        return bestUnused >= 0 ? bestUnused : bestAny;
    }

    private boolean extractSupportVectorsFromSMO(Instances trainingSet) {
        try {
            Field classifiersField = findField(this.svm.getClass(), "m_classifiers");
            if (classifiersField == null) {
                return false;
            }
            classifiersField.setAccessible(true);
            Object[][] grid = (Object[][]) classifiersField.get(this.svm);
            if (grid == null) {
                return false;
            }

            boolean checksTurnedOff = Boolean.TRUE.equals(getField(this.svm, "m_checksTurnedOff"));
            Number seedObj = (Number) getField(this.svm, "m_randomSeed");
            int smoSeed = seedObj != null ? seedObj.intValue() : 1;

            int numClasses = trainingSet.numClasses();
            ArrayList<Attribute> idxAttr = new ArrayList<Attribute>(1);
            idxAttr.add(new Attribute("origIdx"));
            Instances idxHeader = new Instances("idx", idxAttr, 0);
            Instances[] subsets = new Instances[numClasses];
            for (int c = 0; c < numClasses; c++) {
                subsets[c] = new Instances(idxHeader, trainingSet.numInstances());
            }

            int nTrain = trainingSet.numInstances();
            for (int orig = 0; orig < nTrain; orig++) {
                Instance row = trainingSet.instance(orig);
                if (!checksTurnedOff && (row.classIsMissing() || row.weight() <= 0.0)) {
                    continue;
                }
                int cls = (int) row.classValue();
                if (cls >= 0 && cls < numClasses) {
                    subsets[cls].add(new DenseInstance(1.0, new double[] {orig}));
                }
            }

            Random rand = new Random(smoSeed);
            Set<Integer> indices = new LinkedHashSet<Integer>();
            boolean linearKernelSeen = Boolean.TRUE.equals(getField(this.svm, "m_KernelIsLinear"));
            for (int i = 0; i < numClasses; i++) {
                for (int j = i + 1; j < numClasses; j++) {
                    Instances pair =
                            new Instances(idxHeader, subsets[i].numInstances() + subsets[j].numInstances());
                    for (int k = 0; k < subsets[i].numInstances(); k++) {
                        pair.add(subsets[i].instance(k));
                    }
                    for (int k = 0; k < subsets[j].numInstances(); k++) {
                        pair.add(subsets[j].instance(k));
                    }
                    pair.compactify();
                    pair.randomize(rand);

                    if (i >= grid.length || grid[i] == null || j >= grid[i].length) {
                        continue;
                    }
                    Object binSmo = grid[i][j];
                    if (binSmo == null) {
                        continue;
                    }

                    int nPair = pair.numInstances();
                    Field svSetField = findField(binSmo.getClass(), "m_supportVectors");
                    Object svSet = null;
                    if (svSetField != null) {
                        svSetField.setAccessible(true);
                        svSet = svSetField.get(binSmo);
                    }
                    if (svSet != null) {
                        Method getNext = svSet.getClass().getMethod("getNext", int.class);
                        int idx = ((Integer) getNext.invoke(svSet, -1)).intValue();
                        while (idx != -1) {
                            if (idx >= 0 && idx < nPair) {
                                indices.add((int) pair.instance(idx).value(0));
                            }
                            idx = ((Integer) getNext.invoke(svSet, idx)).intValue();
                        }
                    } else {
                        Field alphaField = findField(binSmo.getClass(), "m_alpha");
                        if (alphaField != null) {
                            alphaField.setAccessible(true);
                            double[] alphas = (double[]) alphaField.get(binSmo);
                            if (alphas != null) {
                                int limit = Math.min(alphas.length, nPair);
                                for (int idx = 0; idx < limit; idx++) {
                                    if (alphas[idx] > 0.0) {
                                        indices.add((int) pair.instance(idx).value(0));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (indices.isEmpty() && linearKernelSeen && !this.warnedLinearSmo) {
                this.warnedLinearSmo = true;
                System.err.println(
                        "OISVM warning: Weka SMO with linear PolyKernel (-E 1.0) discards individual support vectors; "
                                + "configure a non-linear kernel (e.g. RBFKernel) or LibSVM for SV retention.");
            }
            for (Integer origIdx : indices) {
                Instance svInst = trainingSet.instance(origIdx.intValue());
                this.SV.add(new Prototipo(GNG.extractFeatures(svInst), (int) svInst.classValue()));
            }
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private void writeObject(ObjectOutputStream out) throws IOException {
        out.defaultWriteObject();
        writePrototipoList(out, this.G);
        writePrototipoList(out, this.SV);
    }

    private void readObject(ObjectInputStream in) throws IOException, ClassNotFoundException {
        in.defaultReadObject();
        this.G = readPrototipoList(in);
        this.SV = readPrototipoList(in);
    }

    private static void writePrototipoList(ObjectOutputStream out, ArrayList<Prototipo> list) throws IOException {
        if (list == null) {
            out.writeInt(-1);
            return;
        }
        out.writeInt(list.size());
        for (int i = 0; i < list.size(); i++) {
            Prototipo p = list.get(i);
            out.writeInt(p.getClase());
            int len = p.w != null ? p.w.length : 0;
            out.writeInt(len);
            for (int k = 0; k < len; k++) {
                out.writeDouble(p.w[k]);
            }
        }
    }

    private static ArrayList<Prototipo> readPrototipoList(ObjectInputStream in) throws IOException {
        int size = in.readInt();
        if (size < 0) {
            return null;
        }
        ArrayList<Prototipo> list = new ArrayList<Prototipo>(size);
        for (int i = 0; i < size; i++) {
            int cls = in.readInt();
            int len = in.readInt();
            double[] weights = new double[len];
            for (int k = 0; k < len; k++) {
                weights[k] = in.readDouble();
            }
            list.add(new Prototipo(weights, cls));
        }
        return list;
    }

    private Field findField(Class<?> cls, String name) {
        Class<?> curr = cls;
        while (curr != null) {
            try {
                return curr.getDeclaredField(name);
            } catch (NoSuchFieldException e) {
                curr = curr.getSuperclass();
            }
        }
        return null;
    }

    @Override
    public double[] getVotesForInstance(Instance inst) {
        double[] votes = new double[inst.numClasses()];
        if (!this.isClassificationEnabled || this.svm == null) {
            for (int i = 0; i < votes.length; i++) {
                votes[i] = 1.0 / votes.length;
            }
        } else {
            try {
                votes = this.svm.distributionForInstance(inst);
            } catch (Exception e) {
                for (int i = 0; i < votes.length; i++) {
                    votes[i] = 1.0 / votes.length;
                }
            }
        }
        return votes;
    }

    public void buildClassifier(Instances trainingData) throws Exception {
        if (!(this.svm instanceof UpdateableClassifier)) {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
            this.svm.buildClassifier(trainingData);
            this.isBufferStoring = false;
        }
    }

    public void createWekaClassifier(String[] options) throws Exception {
        String classifierName = options[0];
        String[] newoptions = options.clone();
        newoptions[0] = "";
        this.svm = weka.classifiers.AbstractClassifier.forName(classifierName, newoptions);
    }

    protected Object getField(Object o, String name) {
        if (o == null) {
            return null;
        }
        try {
            Field f = findField(o.getClass(), name);
            if (f == null) {
                return null;
            }
            f.setAccessible(true);
            return f.get(o);
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        out.append("Online Incremental SVM by Andres L. Suarez-Cetrulo");
        if (this.svm != null) {
            out.append(". ").append(this.svm.toString());
        }
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
            new Measurement("retained support vectors", this.SV != null ? this.SV.size() : 0)
        };
    }
}
