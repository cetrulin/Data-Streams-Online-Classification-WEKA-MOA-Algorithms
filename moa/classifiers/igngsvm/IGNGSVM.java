/*
 *    IGNGSVM.java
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
package moa.classifiers.igngsvm;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.Random;
import java.util.Set;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.igngsvm.gng.GNG;
import moa.classifiers.igngsvm.gng.GUnit;
import moa.core.Measurement;
import moa.options.FloatOption;
import moa.options.IntOption;
import moa.options.WEKAClassOption;
import weka.classifiers.Classifier;
import weka.classifiers.UpdateableClassifier;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.SMOTE;
import weka.filters.supervised.instance.WilsonEditing;

/**
 * Incremental Growing Neural Gas Support Vector Machine (iGNGSVM) for legacy
 * MOA 2012 / Weka streams.
 *
 * <p>Combines per-class Growing Neural Gas ({@link GNG}) prototype reduction,
 * optional SMOTE class balancing, Support Vector inheritance, Wilson's Edited
 * Nearest-Neighbor ({@link WilsonEditing}) noise filtering, and a Weka SVM
 * classifier ({@code LibSVM} by default, or {@code SMO}) trained incrementally
 * over data blocks.</p>
 *
 * <p>Reference: Andres L. Suarez-Cetrulo, Alejandro Cervantes. An online
 * classification algorithm for large scale data streams: iGNGSVM.
 * Neurocomputing, 262:67-76, 2017. DOI: 10.1016/j.neucom.2016.12.093.</p>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class IGNGSVM extends AbstractClassifier {

    private static final long serialVersionUID = 1L;

    public IntOption blocksSizeOption = new IntOption("blocksSize", 't', "Block size.", 10100);
    public IntOption blocksModeOption = new IntOption(
            "blocksMode", 'T', "Block trigger mode (0: fixed block size, non-zero: attribute 0 change).", 0);

    public IntOption lambdaOption = new IntOption("lambda", 'l', "Steps between GNG unit insertions.", 100);
    public IntOption maxAgeOption = new IntOption("maxAge", 'm', "Maximum GNG edge age.", 200);
    public FloatOption alfaOption = new FloatOption("alfa", 'a', "GNG error reduction factor on insertion.", 0.5);
    public FloatOption constantOption = new FloatOption("d", 'd', "GNG global error decay factor.", 0.995);
    public FloatOption BepsilonOption = new FloatOption("epsilonB", 'Z', "GNG winner learning rate.", 0.2);
    public FloatOption NepsilonOption = new FloatOption("epsilonN", 'K', "GNG neighbor learning rate.", 0.006);
    public IntOption stoppingCriteriaOption = new IntOption(
            "stoppingCriteria", 'c', "Fixed GNG prototypes created per class when stoppingMode = 0.", 0);
    public FloatOption stoppingModeOption = new FloatOption(
            "stoppingMode", 'Q', "Target GNG prototypes as percentage of class block (0 uses stoppingCriteria).", 20);
    public IntOption svInheritanceOption = new IntOption(
            "svInheritance", 'e', "SV inheritance mode (0: iGNGSVM1 post-GNG, 1: iGNGSVM2 pre-GNG, >1: none).", 0);
    public IntOption smoteNeighborsOption = new IntOption(
            "smoteNeighbors", 'X', "Nearest neighbors in SMOTE (0 disables SMOTE).", 5);

    /**
     * Weka base classifier trained on each reduced block. Note that {@code LibSVM}
     * operates on unscaled features unless {@code -Z} is passed, whereas Weka {@code SMO}
     * normalizes features to {@code [0, 1]} internally by default ({@code -N 0}).
     * Weka {@code SMO} with a linear {@code PolyKernel} ({@code -E 1.0}) collapses
     * support vectors into primal weights; use a non-linear kernel (such as
     * {@code RBFKernel} or {@code PolyKernel -E 2.0}) or {@code LibSVM} when Support
     * Vector inheritance is enabled.
     */
    public WEKAClassOption baseLearnerOption = new WEKAClassOption(
            "baseLearner",
            'b',
            "Weka classifier to train.",
            Classifier.class,
            "weka.classifiers.functions.LibSVM");

    public IntOption wilsonNeighborsOption = new IntOption(
            "wilsonNeighbors", 'n', "Number of nearest neighbors for Wilson Editing.", 3);
    public IntOption wilsonIterationsOption = new IntOption(
            "wilsonIterations", 'V', "Number of Wilson Editing passes per block.", 1);
    public IntOption wilsonModeOption = new IntOption(
            "wilsonMode", 'M', "Wilson mode (0: full population, 1: inherited SVs subpopulation only).", 0);

    public Classifier svm;
    private ArrayList<ArrayList<GUnit>> S;
    public ArrayList<GUnit> SV;

    protected int numberInstances;
    protected Instances TS;
    public ArrayList<Instances> TSi;
    protected Instances instancesBuffer;
    protected boolean isClassificationEnabled;
    protected boolean isBufferStoring;
    protected double firstAttrBoundaryValue;

    protected boolean m_debug = false;
    protected boolean m_exportS = false;
    protected boolean m_export = false;
    private transient boolean warnedLinearSmo;

    @Override
    public boolean isRandomizable() {
        return false;
    }

    @Override
    public void resetLearningImpl() {
        this.SV = new ArrayList<GUnit>();
        this.S = new ArrayList<ArrayList<GUnit>>();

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
                this.firstAttrBoundaryValue = inst.numAttributes() > 0 ? inst.value(0) : 0.0;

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
                Instance copied = (Instance) inst.copy();
                // Trigger block training either on attribute-0 boundary changes (-T 1) or at fixed block size (-T 0).
                if (this.blocksModeOption.getValue() != 0) {
                    if (copied.value(0) != this.firstAttrBoundaryValue) {
                        if (this.instancesBuffer.numInstances() >= 1) {
                            trainBufferedBlock(inst);
                        }
                        this.firstAttrBoundaryValue = copied.value(0);
                    }
                    this.instancesBuffer.add(copied);
                } else {
                    this.instancesBuffer.add(copied);
                    if (this.instancesBuffer.numInstances() >= this.blocksSizeOption.getValue()) {
                        trainBufferedBlock(inst);
                    }
                }
            }
        } catch (Exception e) {
            if (this.m_debug) {
                e.printStackTrace();
            } else {
                System.err.println("IGNGSVM training error: " + e.getMessage());
            }
        }
    }

    private void trainBufferedBlock(Instance inst) throws Exception {
        ArrayList<Double> labels = new ArrayList<Double>();
        ArrayList<Instances> Splus = new ArrayList<Instances>();
        Instances header = new Instances(inst.dataset(), 0);
        this.TS = new Instances(this.instancesBuffer);
        this.TSi = new ArrayList<Instances>();
        this.isBufferStoring = false;
        try {
            this.S.clear();

            // Partition buffered block TS into per-class subsets TSi.
            for (int i = 0; i < this.TS.numInstances(); i++) {
                Instance sample = (Instance) this.TS.get(i).copy();
                appendByClass(sample, labels, this.TSi, header);
            }

            // SV inheritance mode 1 (iGNGSVM2): merge previous SVs into class blocks before GNG.
            Instances inheritedSVs = new Instances(header, 0);
            if (this.svInheritanceOption.getValue() == 1) {
                for (int i = 0; i < this.SV.size(); i++) {
                    GUnit svUnit = this.SV.get(i);
                    inheritedSVs.add(buildInstanceFromWeights(header, svUnit.w, svUnit.getLabel()));
                }
                for (int i = 0; i < inheritedSVs.numInstances(); i++) {
                    appendByClass((Instance) inheritedSVs.get(i).copy(), labels, this.TSi, header);
                }
            }

            // Train one independent GNG topology per class subset TSi.
            for (int i = 0; i < this.TSi.size(); i++) {
                Instances subset = this.TSi.get(i);
                GNG gng = new GNG();
                gng.resetLearningImpl();
                gng.lambdaOption = this.lambdaOption;
                gng.alfaOption = this.alfaOption;
                gng.maxAgeOption = this.maxAgeOption;
                gng.constantOption = this.constantOption;
                gng.BepsilonOption = this.BepsilonOption;
                gng.NepsilonOption = this.NepsilonOption;

                // Determine GNG prototype budget as a percentage of |TSi| (-Q > 0) or a fixed count (-c).
                int targetCreated;
                if (this.stoppingModeOption.getValue() > 0.0) {
                    int percentStop = (int) ((this.stoppingModeOption.getValue() * (double) subset.numInstances()) / 100.0);
                    targetCreated = (percentStop >= 1)
                            ? percentStop
                            : Math.max(1, this.stoppingCriteriaOption.getValue());
                } else {
                    targetCreated = Math.max(1, this.stoppingCriteriaOption.getValue());
                }
                IntOption stopTSi = (IntOption) this.stoppingCriteriaOption.copy();
                stopTSi.setValue(targetCreated);
                gng.stoppingCriteriaOption = stopTSi;

                // Feed class instances cyclically until targetCreated prototypes are inserted (or a single pass if degenerate).
                if (subset.numInstances() == 1 || !hasAtLeastTwoDistinctVectors(subset)) {
                    for (int j = 0; j < subset.numInstances(); j++) {
                        gng.trainOnInstanceImpl(subset.get(j));
                    }
                } else {
                    int maxSteps = Math.max(
                            subset.numInstances() * 2,
                            (targetCreated + 2) * Math.max(1, this.lambdaOption.getValue()) * 2);
                    int steps = 0;
                    int j = 0;
                    while (gng.getNumberOfPrototypesCreated() < targetCreated && steps < maxSteps) {
                        gng.trainOnInstanceImpl(subset.get(j));
                        steps++;
                        j++;
                        if (j >= subset.numInstances()) {
                            j = 0;
                        }
                    }
                }
                this.S.add(gng.getS());
            }

            if (this.m_exportS) {
                for (int i = 0; i < this.S.size(); i++) {
                    for (int j = 0; j < this.S.get(i).size(); j++) {
                        System.out.println(this.S.get(i).get(j) + ", " + labels.get(i));
                    }
                }
            }

            // Convert per-class GNG prototype sets Si into labeled Weka datasets Splus.
            for (int i = 0; i < this.S.size(); i++) {
                Instances clsPrototypes = new Instances(header, this.S.get(i).size());
                double clsValue = labels.get(i).doubleValue();
                for (int k = 0; k < this.S.get(i).size(); k++) {
                    clsPrototypes.add(buildInstanceFromWeights(header, this.S.get(i).get(k).w, clsValue));
                }
                Splus.add(clsPrototypes);
            }

            // Balance minority prototype subsets up to the largest class size via SMOTE when enabled (-X > 0).
            int smoteK = this.smoteNeighborsOption.getValue();
            if (smoteK > 0 && Splus.size() > 1) {
                int greatestCount = 0;
                for (int i = 0; i < Splus.size(); i++) {
                    if (Splus.get(i).numInstances() > greatestCount) {
                        greatestCount = Splus.get(i).numInstances();
                    }
                }
                for (int i = 0; i < Splus.size(); i++) {
                    Instances clsSet = Splus.get(i);
                    int nCls = clsSet.numInstances();
                    if (nCls > 0 && nCls < greatestCount) {
                        if (nCls == 1) {
                            Instances padded = new Instances(clsSet, greatestCount);
                            for (int g = 0; g < greatestCount; g++) {
                                padded.add((Instance) clsSet.get(0).copy());
                            }
                            Splus.set(i, padded);
                        } else {
                            SMOTE smote = new SMOTE();
                            smote.setInputFormat(clsSet);
                            smote.setNearestNeighbors(Math.min(smoteK, nCls - 1));
                            smote.setPercentage(((double) (greatestCount - nCls) / (double) nCls) * 100.0);
                            Splus.set(i, Filter.useFilter(clsSet, smote));
                        }
                    }
                }
            }

            // Merge all class prototype subsets Splus into a single training set Temp.
            Instances Temp = new Instances(header, 0);
            for (int i = 0; i < Splus.size(); i++) {
                for (int j = 0; j < Splus.get(i).numInstances(); j++) {
                    Temp.add(Splus.get(i).get(j));
                }
            }

            // SV inheritance mode 0 (iGNGSVM1): merge prototypes with SVs from the previous block.
            inheritedSVs = new Instances(header, 0);
            if (this.svInheritanceOption.getValue() == 0) {
                for (int i = 0; i < this.SV.size(); i++) {
                    GUnit svUnit = this.SV.get(i);
                    Instance instSV = buildInstanceFromWeights(header, svUnit.w, svUnit.getLabel());
                    if (this.wilsonModeOption.getValue() == 0) {
                        Temp.add(instSV);
                    } else {
                        inheritedSVs.add(instSV);
                    }
                }
            }

            // Apply Wilson's Edited Nearest-Neighbor pruning across full Temp (-M 0) or only on inherited SVs (-M 1).
            int wilsonPasses = this.wilsonIterationsOption.getValue();
            int wilsonMode = this.wilsonModeOption.getValue();
            if (wilsonPasses > 0) {
                if (wilsonMode == 1) {
                    // Subpopulation mode filters inheritedSVs against fixed current prototypes S* and returns S* U retained SVs.
                    int classesBefore = countDistinctClassesUnion(Temp, inheritedSVs);
                    WilsonEditing filterW = new WilsonEditing();
                    filterW.setDebug(this.m_debug);
                    filterW.setNearestNeighbors(this.wilsonNeighborsOption.getValue());
                    filterW.setWilsonMode(1);
                    filterW.setWilsonSubPopulation(inheritedSVs);
                    filterW.setInputFormat(Temp);
                    Instances edited = Filter.useFilter(Temp, filterW);
                    if (countDistinctClasses(edited) >= Math.min(2, classesBefore)) {
                        Temp = edited;
                    } else {
                        for (int i = 0; i < inheritedSVs.numInstances(); i++) {
                            Temp.add(inheritedSVs.get(i));
                        }
                    }
                } else {
                    for (int pass = 0; pass < wilsonPasses; pass++) {
                        WilsonEditing filterW = new WilsonEditing();
                        filterW.setDebug(this.m_debug);
                        filterW.setNearestNeighbors(this.wilsonNeighborsOption.getValue());
                        filterW.setWilsonMode(0);
                        filterW.setInputFormat(Temp);
                        Instances edited = Filter.useFilter(Temp, filterW);
                        if (countDistinctClasses(edited) >= Math.min(2, countDistinctClasses(Temp))) {
                            Temp = edited;
                        }
                    }
                }
            } else if (wilsonMode == 1 && inheritedSVs.numInstances() > 0) {
                for (int i = 0; i < inheritedSVs.numInstances(); i++) {
                    Temp.add(inheritedSVs.get(i));
                }
            }

            if (Temp.numInstances() == 0) {
                Temp = new Instances(this.TS);
            }

            // Train the base SVM on the edited prototype set and extract the updated Support Vectors.
            buildClassifier(Temp);
            this.isClassificationEnabled = true;

            updateSupportVectors(Temp);

            if (this.m_export) {
                System.out.println("IGNGSVM block trained (prototypes="
                        + Temp.numInstances() + ", SVs=" + this.SV.size() + ")");
            }
        } finally {
            this.S.clear();
            this.instancesBuffer = new Instances(header, 0);
            this.isBufferStoring = true;
        }
    }

    private void appendByClass(
            Instance sample, ArrayList<Double> labels, ArrayList<Instances> buckets, Instances header) {
        double clsVal = sample.classValue();
        int idx = labels.indexOf(clsVal);
        if (idx >= 0) {
            buckets.get(idx).add(sample);
        } else {
            Instances bucket = new Instances(header, 0);
            bucket.add(sample);
            buckets.add(bucket);
            labels.add(clsVal);
        }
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

    private int countDistinctClassesUnion(Instances first, Instances second) {
        Set<Integer> seen = new LinkedHashSet<Integer>();
        for (int i = 0; i < first.numInstances(); i++) {
            if (!first.get(i).classIsMissing()) {
                seen.add((int) first.get(i).classValue());
            }
        }
        for (int i = 0; i < second.numInstances(); i++) {
            if (!second.get(i).classIsMissing()) {
                seen.add((int) second.get(i).classValue());
            }
        }
        return seen.size();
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

    private boolean hasAtLeastTwoDistinctVectors(Instances subset) {
        if (subset.numInstances() < 2) {
            return false;
        }
        double[] first = GNG.extractFeatures(subset.get(0));
        for (int i = 1; i < subset.numInstances(); i++) {
            if (!Arrays.equals(first, GNG.extractFeatures(subset.get(i)))) {
                return true;
            }
        }
        return false;
    }

    private Instance buildInstanceFromWeights(Instances header, double[] weights, double classValue) {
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
            vals[classIdx] = classValue;
        }
        DenseInstance out = new DenseInstance(1.0, vals);
        out.setDataset(header);
        return out;
    }

    private void updateSupportVectors(Instances trainingSet) {
        ArrayList<GUnit> priorSV = new ArrayList<GUnit>(this.SV);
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

    /**
     * Reconstructs dense Support Vectors from LibSVM's 1-based sparse {@code svm_node[][]} array.
     */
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
                        this.SV.add(new GUnit(GNG.extractFeatures(origInst), svClass));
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
                this.SV.add(new GUnit(dense, svClass));
            }
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private int resolveLibSvmClass(int svIndex, int[] nSV, int[] label) {
        int offset = 0;
        for (int c = 0; c < nSV.length; c++) {
            if (svIndex < offset + nSV[c]) {
                return label[c];
            }
            offset += nSV[c];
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
            ArrayList<weka.core.Attribute> idxAttr = new ArrayList<weka.core.Attribute>(1);
            idxAttr.add(new weka.core.Attribute("origIdx"));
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
            if (indices.isEmpty()
                    && linearKernelSeen
                    && this.svInheritanceOption.getValue() <= 1
                    && !this.warnedLinearSmo) {
                this.warnedLinearSmo = true;
                System.err.println(
                        "IGNGSVM warning: Weka SMO with linear PolyKernel (-E 1.0) discards individual support vectors; "
                                + "configure a non-linear kernel (e.g. RBFKernel) or LibSVM when SV inheritance is enabled.");
            }
            for (Integer origIdx : indices) {
                Instance svInst = trainingSet.instance(origIdx.intValue());
                this.SV.add(new GUnit(GNG.extractFeatures(svInst), (int) svInst.classValue()));
            }
            return true;
        } catch (Exception e) {
            return false;
        }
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
        out.append("iGNGSVM by Andres L. Suarez-Cetrulo");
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
