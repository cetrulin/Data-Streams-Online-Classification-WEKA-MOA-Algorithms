/*
 *    GNG.java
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
package moa.classifiers.igngsvm.gng;

import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import moa.cluster.Clustering;
import moa.clusterers.AbstractClusterer;
import moa.core.Measurement;
import moa.options.FloatOption;
import moa.options.IntOption;
import weka.core.Instance;

/**
 * Growing Neural Gas (Fritzke, 1995) topology learner for MOA 2012 / Weka streams.
 *
 * <p>Reference: Bernd Fritzke. A Growing Neural Gas Network Learns Topologies.
 * Advances in Neural Information Processing Systems 7 (NIPS 1994), MIT Press, 1995.</p>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class GNG extends AbstractClusterer {

    private static final long serialVersionUID = 1L;

    public IntOption lambdaOption = new IntOption("lambda", 'l', "Steps between unit insertions.", 100);
    public FloatOption alfaOption = new FloatOption("alfa", 'a', "Error reduction factor on insertion.", 0.5);
    public IntOption maxAgeOption = new IntOption("maxAge", 'm', "Maximum edge age.", 200);
    public FloatOption constantOption = new FloatOption("d", 'd', "Global error decay factor.", 0.995);
    public FloatOption BepsilonOption = new FloatOption("epsilonB", 'e', "Winner learning rate.", 0.2);
    public FloatOption NepsilonOption = new FloatOption("epsilonN", 'n', "Neighbor learning rate.", 0.006);
    public IntOption stoppingCriteriaOption = new IntOption(
            "stoppingCriteria", 'c', "Maximum interpolated units to create.", 100);

    private ArrayList<GUnit> S;
    private long instancesSeen;
    private int neuronsCreated;
    private double lastNearestDist;

    private GUnit[] getNearest(double[] pattern) {
        GUnit[] nearest = new GUnit[2];
        double d1 = Double.POSITIVE_INFINITY;
        double d2 = Double.POSITIVE_INFINITY;

        for (int i = 0; i < this.S.size(); i++) {
            GUnit candidate = this.S.get(i);
            double distSq = GUnit.distSquared(pattern, candidate.w);
            if (distSq < d1) {
                d2 = d1;
                nearest[1] = nearest[0];
                d1 = distSq;
                nearest[0] = candidate;
            } else if (distSq < d2) {
                d2 = distSq;
                nearest[1] = candidate;
            }
        }
        this.lastNearestDist = Math.sqrt(d1);
        return nearest;
    }

    private boolean hasUnitWithWeights(double[] pattern) {
        for (int i = 0; i < this.S.size(); i++) {
            if (Arrays.equals(this.S.get(i).w, pattern)) {
                return true;
            }
        }
        return false;
    }

    public static double[] extractFeatures(Instance inst) {
        int classIdx = inst.classIndex();
        int numAttrs = inst.numAttributes();
        int featLen = classIdx >= 0 ? (numAttrs - 1) : numAttrs;
        double[] pattern = new double[featLen];
        int pos = 0;
        for (int i = 0; i < numAttrs; i++) {
            if (i == classIdx) {
                continue;
            }
            pattern[pos++] = inst.value(i);
        }
        return pattern;
    }

    @Override
    public boolean isRandomizable() {
        return false;
    }

    public ArrayList<GUnit> getS() {
        return this.S;
    }

    @Override
    public Clustering getClusteringResult() {
        return null;
    }

    @Override
    public void resetLearningImpl() {
        this.S = new ArrayList<GUnit>();
        this.instancesSeen = 0;
        this.neuronsCreated = 0;
        this.lastNearestDist = 0.0;
    }

    public int getNumberOfPrototypesCreated() {
        return this.neuronsCreated;
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        if (inst == null) {
            return;
        }
        // 1. Extract numeric feature vector (excluding the class attribute).
        double[] pattern = extractFeatures(inst);
        for (int i = 0; i < pattern.length; i++) {
            if (Double.isNaN(pattern[i]) || Double.isInfinite(pattern[i])) {
                return;
            }
        }

        this.instancesSeen++;

        // Seed the network with the first two distinct input patterns (label 0; GNG is unsupervised per class).
        if (GUnit.getNumberOfGPrototypes(this.S) < 2) {
            if (!hasUnitWithWeights(pattern)) {
                this.S.add(new GUnit(pattern, 0));
            }
            return;
        }

        if (this.neuronsCreated >= this.stoppingCriteriaOption.getValue()) {
            return;
        }

        // 2. Locate the nearest unit s1 and second-nearest unit s2.
        GUnit[] best = getNearest(pattern);
        GUnit s1 = best[0];
        GUnit s2 = best[1];
        if (s1 == null || s2 == null) {
            return;
        }

        // 3. Age all edges of s1 and add its Euclidean distance to the input to its local error.
        s1.updateAges();
        s1.setError(s1.getError() + this.lastNearestDist);

        // 4. Move s1 and its direct topological neighbors toward the input pattern using epsilon_b and epsilon_n.
        s1.updateW(this.BepsilonOption.getValue(), pattern);
        final double nepsilon = this.NepsilonOption.getValue();
        final int nSize = s1.neighbors.size();
        for (int j = 0; j < nSize; j++) {
            GEdge edge = s1.neighbors.get(j);
            GUnit nb = (edge.p0 != s1) ? edge.p0 : edge.p1;
            nb.updateW(nepsilon, pattern);
        }

        // 5. Connect s1 and s2, or reset their existing edge age to 0.
        GEdge c = s1.searchEdge(s2);
        if (c == null) {
            s1.addNeighbor(s2);
        } else {
            c.age = 0;
        }

        // 6. Remove edges reaching maxAge and purge any resulting isolated units.
        if (s1.purgeGEdgesAndCheck(this.maxAgeOption.getValue())) {
            for (int k = 0; k < this.S.size(); k++) {
                if (this.S.get(k).neighbors.isEmpty()) {
                    this.S.remove(k);
                    k--;
                }
            }
        }

        // 7. Every lambda steps, insert a new unit r halfway between max-error unit q and its worst neighbor f.
        if (this.instancesSeen > 0
                && this.instancesSeen % this.lambdaOption.getValue() == 0
                && !this.S.isEmpty()) {
            GUnit q = this.S.get(0);
            double greatest = q.getError();
            for (int i = 1; i < this.S.size(); i++) {
                GUnit current = this.S.get(i);
                if (current.getError() > greatest) {
                    greatest = current.getError();
                    q = current;
                }
            }

            if (!q.neighbors.isEmpty()) {
                GEdge firstEdge = q.neighbors.get(0);
                GUnit f = (firstEdge.p0 == q) ? firstEdge.p1 : firstEdge.p0;
                double maxNeighborErr = f.getError();
                for (int i = 1; i < q.neighbors.size(); i++) {
                    GEdge edge = q.neighbors.get(i);
                    GUnit nb = (edge.p0 == q) ? edge.p1 : edge.p0;
                    if (nb.getError() > maxNeighborErr) {
                        maxNeighborErr = nb.getError();
                        f = nb;
                    }
                }

                // Interpolate r between q and f, rewire q-r-f in place of q-f, and scale q and f errors by alpha.
                double[] wr = new double[q.w.length];
                for (int i = 0; i < wr.length; i++) {
                    wr[i] = 0.5 * (q.w[i] + f.w[i]);
                }
                GUnit r = new GUnit(wr, 0);
                r.addNeighbor(q);
                r.addNeighbor(f);
                q.removeNeighbor(f);

                double alpha = this.alfaOption.getValue();
                q.setError(q.getError() * alpha);
                f.setError(f.getError() * alpha);
                r.setError(q.getError());

                this.S.add(r);
                this.neuronsCreated++;
            }
        }

        // 8. Decay all unit error variables by factor d.
        double decay = this.constantOption.getValue();
        for (int i = 0; i < this.S.size(); i++) {
            GUnit current = this.S.get(i);
            current.setError(current.getError() * decay);
        }
    }

    private void writeObject(ObjectOutputStream out) throws IOException {
        // Flatten bidirectional GUnit/GEdge adjacency cycles into index triples (i, j, age) to avoid StackOverflowError.
        out.defaultWriteObject();
        if (this.S == null) {
            out.writeInt(0);
            return;
        }
        Map<GUnit, Integer> unitIndex = new IdentityHashMap<GUnit, Integer>(this.S.size());
        for (int i = 0; i < this.S.size(); i++) {
            unitIndex.put(this.S.get(i), i);
        }
        List<int[]> flatEdges = new ArrayList<int[]>();
        for (int i = 0; i < this.S.size(); i++) {
            GUnit u = this.S.get(i);
            if (u.neighbors == null) {
                continue;
            }
            for (int j = 0; j < u.neighbors.size(); j++) {
                GEdge edge = u.neighbors.get(j);
                GUnit other = (edge.p0 == u) ? edge.p1 : edge.p0;
                Integer otherIdx = unitIndex.get(other);
                if (otherIdx != null && i < otherIdx.intValue()) {
                    flatEdges.add(new int[] {i, otherIdx.intValue(), edge.age});
                }
            }
        }
        out.writeInt(flatEdges.size());
        for (int[] rec : flatEdges) {
            out.writeInt(rec[0]);
            out.writeInt(rec[1]);
            out.writeInt(rec[2]);
        }
    }

    private void readObject(ObjectInputStream in) throws IOException, ClassNotFoundException {
        in.defaultReadObject();
        int edgeCount = in.readInt();
        for (int e = 0; e < edgeCount; e++) {
            int idx0 = in.readInt();
            int idx1 = in.readInt();
            int age = in.readInt();
            if (this.S != null && idx0 >= 0 && idx0 < this.S.size() && idx1 >= 0 && idx1 < this.S.size()) {
                GUnit u0 = this.S.get(idx0);
                GUnit u1 = this.S.get(idx1);
                GEdge restored = new GEdge(u0, u1, age);
                u0.neighbors.add(restored);
                u1.neighbors.add(restored);
            }
        }
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return null;
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        out.append("Growing Neural Gas for MOA, implemented by Andres L. Suarez-Cetrulo.");
    }

    @Override
    public double[] getVotesForInstance(Instance inst) {
        return null;
    }
}
