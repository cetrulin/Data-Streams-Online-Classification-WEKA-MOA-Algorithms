/*
 *    GEdge.java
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

import java.io.Serializable;

/**
 * Undirected aged edge connecting two {@link GUnit} prototypes in a
 * Growing Neural Gas ({@link GNG}) topology.
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class GEdge implements Serializable {

    private static final long serialVersionUID = 1L;

    public GUnit p0;
    public GUnit p1;
    public int age;

    public GEdge(GUnit p0, GUnit p1) {
        this.p0 = p0;
        this.p1 = p1;
        this.age = 0;
    }

    public GEdge(GUnit p0, GUnit p1, int age) {
        this.p0 = p0;
        this.p1 = p1;
        this.age = age;
    }
}
